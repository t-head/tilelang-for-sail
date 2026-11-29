# todo: support prebuilt tvm

set(TVM_BUILD_FROM_SOURCE TRUE)
set(TVM_SOURCE ${CMAKE_SOURCE_DIR}/3rdparty/tvm)

if(DEFINED ENV{TVM_ROOT})
  if(EXISTS $ENV{TVM_ROOT}/cmake/config.cmake)
    set(TVM_SOURCE $ENV{TVM_ROOT})
    message(STATUS "Using TVM_ROOT from environment variable: ${TVM_SOURCE}")
  endif()
endif()

message(STATUS "Using TVM source: ${TVM_SOURCE}")

set(TVM_INCLUDES
  ${TVM_SOURCE}/include
  ${TVM_SOURCE}/src
  ${TVM_SOURCE}/3rdparty/dlpack/include
)

if(EXISTS ${TVM_SOURCE}/ffi/include)
  list(APPEND TVM_INCLUDES ${TVM_SOURCE}/ffi/include)
elseif(EXISTS ${TVM_SOURCE}/3rdparty/tvm-ffi/include)
  list(APPEND TVM_INCLUDES ${TVM_SOURCE}/3rdparty/tvm-ffi/include)
endif()

if(EXISTS ${TVM_SOURCE}/3rdparty/tvm-ffi/3rdparty/dlpack/include)
  list(APPEND TVM_INCLUDES ${TVM_SOURCE}/3rdparty/tvm-ffi/3rdparty/dlpack/include)
endif()

# --- Patch 0: Linker.cmake — replace -fuse-ld=lld with -fuse-ld=gold ---
set(linker_cmake "${TVM_SOURCE}/cmake/utils/Linker.cmake")
if(EXISTS "${linker_cmake}")
  file(READ "${linker_cmake}" FILE_CONTENTS)
  if(FILE_CONTENTS MATCHES "-fuse-ld=lld")
    string(REPLACE "-fuse-ld=lld" "-fuse-ld=gold" NEW_CONTENTS "${FILE_CONTENTS}")
    file(WRITE "${linker_cmake}" "${NEW_CONTENTS}")
    message(STATUS "Patched Linker.cmake: replaced -fuse-ld=lld with -fuse-ld=gold")
  endif()
endif()

# --- Patch 1: dlpack.h — add kDLPPU device type ---
set(dlpack_header "${TVM_SOURCE}/3rdparty/tvm-ffi/3rdparty/dlpack/include/dlpack/dlpack.h")
if(EXISTS "${dlpack_header}")
  file(READ "${dlpack_header}" FILE_CONTENTS)
  if(NOT FILE_CONTENTS MATCHES ".*kDLPPU.*")
    string(REPLACE
      "} DLDeviceType;"
      "  /*! \\brief T-HEAD PPU device */\n  kDLPPU = 19,\n} DLDeviceType;"
      NEW_CONTENTS "${FILE_CONTENTS}")
    file(WRITE "${dlpack_header}" "${NEW_CONTENTS}")
    message(STATUS "Patched dlpack.h: added kDLPPU = 19")
  endif()
endif()

# --- Patch 2: device_api.h — add kDLPPU string mapping ---
set(tvm_device_api_header "${TVM_SOURCE}/include/tvm/runtime/device_api.h")
if(EXISTS "${tvm_device_api_header}")
  file(READ "${tvm_device_api_header}" FILE_CONTENTS)
  if(NOT FILE_CONTENTS MATCHES ".*kDLPPU.*")
    string(REPLACE
      "      return \"hexagon\";\n    default:"
      "      return \"hexagon\";\n    case kDLPPU:\n      return \"ppu\";\n    default:"
      NEW_CONTENTS "${FILE_CONTENTS}")
    file(WRITE "${tvm_device_api_header}" "${NEW_CONTENTS}")
    message(STATUS "Patched device_api.h: added kDLPPU string mapping")
  endif()
endif()



# --- Patch 3: tensor.h --- add kDLPPU to IsDirectAddressDevice ---
set(tvm_ffi_tensor_h "${TVM_SOURCE}/3rdparty/tvm-ffi/include/tvm/ffi/container/tensor.h")
if(EXISTS "${tvm_ffi_tensor_h}")
  file(READ "${tvm_ffi_tensor_h}" FILE_CONTENTS)
  if(NOT FILE_CONTENTS MATCHES ".*kDLPPU.*")
    string(REPLACE
      "device.device_type == kDLROCMHost;"
      "device.device_type == kDLROCMHost ||
         device.device_type == kDLPPU;"
      NEW_CONTENTS "${FILE_CONTENTS}")
    file(WRITE "${tvm_ffi_tensor_h}" "${NEW_CONTENTS}")
    message(STATUS "Patched tensor.h: added kDLPPU to IsDirectAddressDevice")
  endif()
endif()


# --- Patch 4: env_context.cc --- kDLCUDA to kDLPPU stream redirect ---
# PPU-only build: redirect kDLCUDA stream ops to kDLPPU
set(tvm_ffi_env_context "${TVM_SOURCE}/3rdparty/tvm-ffi/src/ffi/extra/env_context.cc")
if(USE_PPU AND NOT USE_CUDA AND EXISTS "${tvm_ffi_env_context}")
  file(READ "${tvm_ffi_env_context}" FILE_CONTENTS)
  if(NOT FILE_CONTENTS MATCHES ".*kDLPPU.*")
    string(REPLACE
      "tvm::ffi::EnvContext::ThreadLocal()->SetStream(device_type, device_id, stream,"
      "if (device_type == DLDeviceType::kDLCUDA) {\n    device_type = (int32_t)DLDeviceType::kDLPPU;\n  }\n  tvm::ffi::EnvContext::ThreadLocal()->SetStream(device_type, device_id, stream,"
      NEW_CONTENTS "${FILE_CONTENTS}")
    string(REPLACE
      "return tvm::ffi::EnvContext::ThreadLocal()->GetStream(device_type, device_id);"
      "if (device_type == DLDeviceType::kDLCUDA) {\n    device_type = (int32_t)DLDeviceType::kDLPPU;\n  }\n  return tvm::ffi::EnvContext::ThreadLocal()->GetStream(device_type, device_id);"
      NEW_CONTENTS "${NEW_CONTENTS}")
    file(WRITE "${tvm_ffi_env_context}" "${NEW_CONTENTS}")
    message(STATUS "Patched env_context.cc: kDLCUDA -> kDLPPU stream redirect")
  endif()
endif()

# Scope positive loop-extent assumptions to the loop body, preserving zero-trip loops.
# Backport: https://github.com/tile-ai/tvm/pull/86
# Apache TVM source: 434dc7636e06c6c4a25eb1845869b596199c51bb
function(tilelang_patch_tvm_loop_analysis relative_path before after)
  set(source_file "${TVM_SOURCE}/${relative_path}")
  file(READ "${source_file}" contents)
  string(FIND "${contents}" "${after}" patched_position)
  if(NOT patched_position EQUAL -1)
    return()
  endif()
  string(FIND "${contents}" "${before}" original_position)
  if(original_position EQUAL -1)
    message(FATAL_ERROR
      "Cannot apply TVM loop-analysis fix to ${source_file}: unexpected source. "
      "Check compatibility with https://github.com/tile-ai/tvm/pull/86")
  endif()
  string(REPLACE "${before}" "${after}" contents "${contents}")
  file(WRITE "${source_file}" "${contents}")
  message(STATUS "Patched ${relative_path}: scope positive loop extents to the body")
endfunction()

tilelang_patch_tvm_loop_analysis("src/arith/ir_mutator_with_analyzer.cc"
[=[    constraint_scope_.Current().Emplace(analyzer_, op->extent > 0);
    return StmtExprMutator::VisitStmt_(op);]=]
[=[

    PrimExpr min = this->VisitExpr(op->min);
    PrimExpr extent = this->VisitExpr(op->extent);
    ffi::Optional<PrimExpr> step{std::nullopt};
    if (op->step.has_value()) {
      step = this->VisitExpr(*op->step);
    }
    Stmt body = constraint_scope_.WithNewScope([&]() -> Stmt {
      constraint_scope_.Current().Emplace(analyzer_, extent > 0);
      return this->VisitStmt(op->body);
    });
    if (min.same_as(op->min) && extent.same_as(op->extent) && body.same_as(op->body) &&
        step.same_as(op->step)) {
      return ffi::GetRef<Stmt>(op);
    } else {
      auto n = this->CopyOnWrite(op);
      n->min = std::move(min);
      n->extent = std::move(extent);
      n->step = std::move(step);
      n->body = std::move(body);
      return Stmt(n);
    }]=])

tilelang_patch_tvm_loop_analysis("src/arith/ir_visitor_with_analyzer.cc"
[=[    constraint_scope_.Current().Emplace(&analyzer_, op->extent > 0);
    StmtExprVisitor::VisitStmt_(op);]=]
[=[    this->VisitExpr(op->min);
    this->VisitExpr(op->extent);
    if (op->step.has_value()) {
      this->VisitExpr(*op->step);
    }
    constraint_scope_.WithNewScope([&]() {
      constraint_scope_.Current().Emplace(&analyzer_, op->extent > 0);
      this->VisitStmt(op->body);
    });]=])

# --- Patch 5: z3_prover_on.cc — swallow z3 exceptions in Z3Prover entry points ---
# Root cause: Z3Prover had no try/catch around its z3 calls, so a z3::exception
# escaped as a fatal error and aborted compilation. The observed trigger is
# the nlsat resource guard throwing "max. memory exceeded" once the
# process-wide z3 allocation counter crosses its limit (upstream issue
# Z3Prover/z3#7822); under a ~170-thread concurrent autotuner every
# subsequent config compile fails with "Auto-tuning failed".
#
# Five entry points let the exception escape. CanProve was the first one
# fixed (solve section). The remaining four: EnterConstraint and Bind(value/
# range) — reached from LegalizeNegativeIndex, where solver push()/assert()
# also run z3 simplify/internalize and throw the same exception — GetModel
# (reached from VerifyParallelLoop) and CountSatisfyingValues (reached from
# ThreadSync, AllSAT loop). The patch wraps every entry in catch
# (z3::exception) with a conservative fallback:
#   * CanProve: return false (unprovable), the same fallback semantics as an
#     rlimit timeout.
#   * EnterConstraint: pop only if the push itself succeeded (solver stack
#     balance), roll back the scope entry, and return a no-op recovery
#     function; the constraint simply stays out of the z3 view.
#   * Bind(value)/Bind(range): roll back the scope entry; the var stays an
#     unbound free variable, which is conservative for CanProve.
#   * GetModel: restore the solver stack and the model flag, then return an
#     empty string (the only caller only uses it for a WARNING
#     counterexample).
#   * CountSatisfyingValues: restore state and return -1, the documented
#     "on error" value, the same conservative meaning as a disabled z3 prover
#     (-2 is reserved for the min_consecutive semantics).
#
# The fix is shipped as a unified diff inside this repository because it
# cannot ride along as a submodule bump: 3rdparty/tvm points at the public
# tile-ai/tvm remote and pushing a fix branch there is out of scope for this
# fork.
#
# Robustness contract:
#   * Idempotent: a marker scan skips re-application (repeated configure is a
#     no-op; after `git submodule update` resets the worktree the patch is
#     simply applied again).
#   * Loud failure: if the patch cannot be applied, or the marker is missing
#     after application, CMake fails with FATAL_ERROR — never silently build
#     an unfixed TVM.
#   * Tools: patch(1) first, then `git apply`, then a CMake-native rewrite so
#     hosts without patch/git still work.
set(_tilelang_z3_prover_src "${TVM_SOURCE}/src/target/z3/z3_prover_on.cc")
set(_tilelang_z3_patch_file
  "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/patches/tvm/0001-z3-exception-catch.patch")
set(_tilelang_z3_marker "z3 exception swallowed, returning unprovable")

if(NOT EXISTS "${_tilelang_z3_prover_src}")
  message(FATAL_ERROR
    "Cannot apply the z3 exception-catch patch: "
    "${_tilelang_z3_prover_src} does not exist. The TVM checkout looks "
    "incomplete; run `git submodule update --init --recursive` and re-run "
    "CMake.")
endif()
if(NOT EXISTS "${_tilelang_z3_patch_file}")
  message(FATAL_ERROR
    "Cannot apply the z3 exception-catch patch: patch file "
    "${_tilelang_z3_patch_file} is missing from the source tree.")
endif()

file(READ "${_tilelang_z3_prover_src}" _tilelang_z3_contents)
string(FIND "${_tilelang_z3_contents}" "${_tilelang_z3_marker}" _tilelang_z3_marker_pos)

if(NOT _tilelang_z3_marker_pos EQUAL -1)
  message(STATUS
    "z3 exception-catch patch already applied to ${_tilelang_z3_prover_src}; "
    "skipping")
else()
  set(_tilelang_z3_applied FALSE)

  find_program(TILELANG_PATCH_EXECUTABLE patch)
  if(TILELANG_PATCH_EXECUTABLE)
    execute_process(
      COMMAND "${TILELANG_PATCH_EXECUTABLE}" -p1 -N -i "${_tilelang_z3_patch_file}"
      WORKING_DIRECTORY "${TVM_SOURCE}"
      RESULT_VARIABLE _tilelang_z3_patch_result
    )
    if(_tilelang_z3_patch_result EQUAL 0)
      set(_tilelang_z3_applied TRUE)
      message(STATUS
        "Applied z3 exception-catch patch via ${TILELANG_PATCH_EXECUTABLE}")
    else()
      message(WARNING
        "patch(1) failed on ${_tilelang_z3_patch_file} (exit "
        "${_tilelang_z3_patch_result}); falling back to git apply")
    endif()
  endif()

  if(NOT _tilelang_z3_applied)
    find_program(TILELANG_GIT_EXECUTABLE git)
    if(TILELANG_GIT_EXECUTABLE)
      execute_process(
        COMMAND "${TILELANG_GIT_EXECUTABLE}" -C "${TVM_SOURCE}" apply
                --whitespace=nowarn "${_tilelang_z3_patch_file}"
        RESULT_VARIABLE _tilelang_z3_git_result
      )
      if(_tilelang_z3_git_result EQUAL 0)
        set(_tilelang_z3_applied TRUE)
        message(STATUS "Applied z3 exception-catch patch via git apply")
      else()
        message(WARNING
          "git apply failed on ${_tilelang_z3_patch_file} (exit "
          "${_tilelang_z3_git_result}); falling back to a CMake-native rewrite")
      endif()
    endif()
  endif()

  if(NOT _tilelang_z3_applied)
    # Last resort: apply in pure CMake (same string-REPLACE pattern as the
    # patches above) so builds also work on hosts without patch(1) or git.
    # The before/after texts mirror the six hunks of
    # 0001-z3-exception-catch.patch one by one.
    set(_tilelang_z3_b1 [==[  std::function<void()> EnterConstraint(const PrimExpr& constraint, bool is_assume=false) {
    scope_stack_.push_back({});
    scope_stack_.back().push_back(Scope{Scope::Constraint, Var(), PrimExpr(), PrimExpr(), PrimExpr(), constraint});
    solver.push();
    this->is_assume = is_assume;
    solver.add(VisitBool(constraint));
    this->is_assume = false;
    auto side_effect_exprs = std::move(side_effect_exprs_);
    side_effect_exprs_.clear();
    if(is_assume) {
]==])
    set(_tilelang_z3_a1 [==[  std::function<void()> EnterConstraint(const PrimExpr& constraint, bool is_assume=false) {
    scope_stack_.push_back({});
    scope_stack_.back().push_back(Scope{Scope::Constraint, Var(), PrimExpr(), PrimExpr(), PrimExpr(), constraint});
    // solver.push()/add() run z3 simplify/internalize and can throw the same
    // resource exceptions as solver.check() (see CanProve). Keep the solver
    // stack balanced on failure: pop only if the push itself succeeded, roll
    // back the scope entry, and return a no-op recovery function so the caller
    // does not pop a level that was never pushed. The constraint simply stays
    // out of the z3 view, which weakens CanProve conservatively, the same
    // fallback direction as a disabled z3 prover.
    bool pushed = false;
    try {
      solver.push();
      pushed = true;
      this->is_assume = is_assume;
      solver.add(VisitBool(constraint));
      this->is_assume = false;
    } catch (z3::exception const& e) {
      this->is_assume = false;
      if (pushed) {
        try { solver.pop(); } catch (...) {}
      }
      scope_stack_.pop_back();
      side_effect_exprs_.clear();
      LOG(INFO) << "Z3Prover::EnterConstraint: z3 api exception swallowed, "
                   "skipping constraint scope: "
                << e.msg();
      return []() {};
    }
    auto side_effect_exprs = std::move(side_effect_exprs_);
    side_effect_exprs_.clear();
    if(is_assume) {
]==])
    set(_tilelang_z3_b2 [==[  bool CanProve(const PrimExpr &expr) {
    if (CheckTrivilBadCases(expr)) return false;
    if (!IsValidDType(expr->dtype)) return false;
    z3::expr_vector constr(*ctx);
    constr.push_back(!ConvertBool(expr));
    auto result = solver.check(constr);
    constr.pop_back();
    return result == z3::unsat;
  }

  /// @brief Binded
  /// @brief Bind a variable to a value or a range
  void Bind(const Var & var, const PrimExpr & value, bool allow_override = false) {
    if (!IsValidDType(var->dtype)) return;
    scope_stack_.back().push_back(Scope{
      Scope::BindValue,
      var,
      value
    });
    // we add the binding whenever the value is pure,
    // because non-pure parts are handling by creating free variables in VisitExpr
    memo_.emplace(var, ConvertInt(value));
  }

  /// @brief Bind a variable to a range
  void Bind(const Var & var, const Range & range, bool allow_override = false) {
    if (!IsValidDType(var->dtype)) return;
    scope_stack_.back().push_back(Scope{
      Scope::BindRange,
      var,
      PrimExpr(),
      range->min,
      range->extent
    });
    // 1. Create a placeholder for the var, and save it in the memo
    //    if the var is overridden later, we can just update the memo, and the old placeholder will be ignored
    auto var_expr = Create(var.as<PrimExprNode>());
    memo_.emplace(var, var_expr);

    // 2. Add constraint on the placeholder
    //    when min_expr >= max_expr, the range is empty, which is under undefined behavior
    //    instead of adding an unsat constraint, we just skip the range constraint to leave it a free var
    if(tirx::is_const_int(range->min) && tirx::is_const_int(range->min + range->extent)) {
      int64_t min_value = *tirx::as_const_int(range->min);
      int64_t max_value = *tirx::as_const_int(range->min + range->extent);
      if(min_value < max_value) {
        solver.add(ctx->int_val(min_value) <= var_expr);
        solver.add(var_expr < ctx->int_val(max_value));
      }
    } else {
      solver.add(ConvertBool(range->extent <= 0 || (range->min <= var && var < range->min + range->extent)));
    }
  }

]==])
    set(_tilelang_z3_a2 [==[  bool CanProve(const PrimExpr &expr) {
    if (CheckTrivilBadCases(expr)) return false;
    if (!IsValidDType(expr->dtype)) return false;
    // Z3 can throw recoverable resource exceptions (e.g. nlsat "max. memory
    // exceeded" when the process-wide Z3 allocation counter crosses its limit,
    // see upstream issue Z3Prover/z3#7822). Swallow them and conservatively
    // report the expression as unprovable, which is the same fallback semantics
    // as an rlimit timeout, so compilation continues unharmed.
    try {
      z3::expr_vector constr(*ctx);
      constr.push_back(!ConvertBool(expr));
      auto result = solver.check(constr);
      constr.pop_back();
      return result == z3::unsat;
    } catch (z3::exception const& e) {
      LOG(INFO) << "Z3Prover::CanProve: z3 exception swallowed, returning unprovable: "
                << e.msg();
      return false;
    }
  }

  /// @brief Binded
  /// @brief Bind a variable to a value or a range
  void Bind(const Var & var, const PrimExpr & value, bool allow_override = false) {
    if (!IsValidDType(var->dtype)) return;
    // ConvertInt hits z3 (Create()/add()) and can throw resource exceptions.
    // Swallow them and leave the var unbound: free-variable semantics is
    // conservative for CanProve. Roll back the scope entry added for this
    // binding; partial memo_ entries are valid z3 exprs and are kept.
    try {
      scope_stack_.back().push_back(Scope{
        Scope::BindValue,
        var,
        value
      });
      // we add the binding whenever the value is pure,
      // because non-pure parts are handling by creating free variables in VisitExpr
      memo_.emplace(var, ConvertInt(value));
    } catch (z3::exception const& e) {
      if (!scope_stack_.back().empty()) {
        scope_stack_.back().pop_back();
      }
      side_effect_exprs_.clear();
      LOG(INFO) << "Z3Prover::Bind(value): z3 api exception swallowed, "
                   "leaving var unbound: "
                << e.msg();
    }
  }

  /// @brief Bind a variable to a range
  void Bind(const Var & var, const Range & range, bool allow_override = false) {
    if (!IsValidDType(var->dtype)) return;
    // Create()/add() can throw z3 resource exceptions (see EnterConstraint).
    // Swallow them and leave the var an unbound free variable, rolling back
    // the scope entry added for this binding.
    try {
      scope_stack_.back().push_back(Scope{
        Scope::BindRange,
        var,
        PrimExpr(),
        range->min,
        range->extent
      });
      // 1. Create a placeholder for the var, and save it in the memo
      //    if the var is overridden later, we can just update the memo, and the old placeholder will be ignored
      auto var_expr = Create(var.as<PrimExprNode>());
      memo_.emplace(var, var_expr);

      // 2. Add constraint on the placeholder
      //    when min_expr >= max_expr, the range is empty, which is under undefined behavior
      //    instead of adding an unsat constraint, we just skip the range constraint to leave it a free var
      if(tirx::is_const_int(range->min) && tirx::is_const_int(range->min + range->extent)) {
        int64_t min_value = *tirx::as_const_int(range->min);
        int64_t max_value = *tirx::as_const_int(range->min + range->extent);
        if(min_value < max_value) {
          solver.add(ctx->int_val(min_value) <= var_expr);
          solver.add(var_expr < ctx->int_val(max_value));
        }
      } else {
        solver.add(ConvertBool(range->extent <= 0 || (range->min <= var && var < range->min + range->extent)));
      }
    } catch (z3::exception const& e) {
      if (!scope_stack_.back().empty()) {
        scope_stack_.back().pop_back();
      }
      side_effect_exprs_.clear();
      LOG(INFO) << "Z3Prover::Bind(range): z3 api exception swallowed, "
                   "leaving var unbound: "
                << e.msg();
    }
  }

]==])
    set(_tilelang_z3_b3 [==[  }

  ffi::String GetModel(const PrimExpr & expr) {
    solver.set("model", true);
    solver.push();
    solver.add(!ConvertBool(expr));
    auto result = solver.check();
    ffi::String model_str;
]==])
    set(_tilelang_z3_a3 [==[  }

  ffi::String GetModel(const PrimExpr & expr) {
    // check()/get_model() can throw the same z3 resource exceptions as
    // CanProve's solve (see the comment there). Keep the solver stack
    // balanced (pop only if the push succeeded) and restore the model flag,
    // then return an empty string: the only caller (verify_parallel_loop)
    // uses the model to print a WARNING counterexample, so an empty model
    // merely drops the diagnostic, the same degraded-but-harmless direction
    // as a disabled z3 prover.
    bool pushed = false;
    try {
    solver.set("model", true);
    solver.push();
    pushed = true;
    solver.add(!ConvertBool(expr));
    auto result = solver.check();
    ffi::String model_str;
]==])
    set(_tilelang_z3_b4 [==[    solver.pop();
    solver.set("model", false);
    return model_str;
  }

  /*!
]==])
    set(_tilelang_z3_a4 [==[    solver.pop();
    solver.set("model", false);
    return model_str;
    } catch (z3::exception const& e) {
      if (pushed) {
        try { solver.pop(); } catch (...) {}
      }
      try { solver.set("model", false); } catch (...) {}
      side_effect_exprs_.clear();
      LOG(INFO) << "Z3Prover::GetModel: z3 api exception swallowed, "
                   "returning empty model: "
                << e.msg();
      return "";
    }
  }

  /*!
]==])
    set(_tilelang_z3_b5 [==[      return -1;
    }

    solver.set("model", true);
    solver.push();

    // Convert the TVM variable to Z3 expression
    z3::expr z3_var = VisitInt(var);
]==])
    set(_tilelang_z3_a5 [==[      return -1;
    }

    // The AllSAT loop (check/get_model/add) can throw z3 resource exceptions.
    // Keep the solver stack balanced (pop only if the push succeeded) and
    // restore the model flag, then return -1, the documented "on error"
    // value: both callers treat it conservatively, matching the z3-disabled
    // fallback. Do not return -2; that value means the min_consecutive
    // requirement was not met and routes callers through a different path.
    bool pushed = false;
    try {

    solver.set("model", true);
    solver.push();
    pushed = true;

    // Convert the TVM variable to Z3 expression
    z3::expr z3_var = VisitInt(var);
]==])
    set(_tilelang_z3_b6 [==[    }

    return count;
  }

private:
]==])
    set(_tilelang_z3_a6 [==[    }

    return count;
    } catch (z3::exception const& e) {
      if (pushed) {
        try { solver.pop(); } catch (...) {}
      }
      try { solver.set("model", false); } catch (...) {}
      side_effect_exprs_.clear();
      LOG(INFO) << "Z3Prover::CountSatisfyingValues: z3 api exception swallowed, "
                   "returning -1: "
                << e.msg();
      return -1;
    }
  }

private:
]==])
    set(_tilelang_z3_changed FALSE)
    foreach(_tilelang_z3_i RANGE 1 6)
      string(FIND "${_tilelang_z3_contents}" "${_tilelang_z3_a${_tilelang_z3_i}}"
        _tilelang_z3_after_pos)
      if(NOT _tilelang_z3_after_pos EQUAL -1)
        # This hunk's result is already present; nothing to do for it.
      else()
        string(FIND "${_tilelang_z3_contents}" "${_tilelang_z3_b${_tilelang_z3_i}}"
          _tilelang_z3_before_pos)
        if(_tilelang_z3_before_pos EQUAL -1)
          message(FATAL_ERROR
            "Cannot apply the z3 exception-catch patch (hunk "
            "${_tilelang_z3_i}) to ${_tilelang_z3_prover_src}: neither "
            "patch(1)/git apply succeeded and the expected unpatched section "
            "is not present. The TVM sources do not match the patch base "
            "(3a10c4d8); inspect the file for .rej/.orig leftovers, "
            "restore it, and re-run CMake.")
        endif()
        string(REPLACE "${_tilelang_z3_b${_tilelang_z3_i}}" "${_tilelang_z3_a${_tilelang_z3_i}}"
          _tilelang_z3_contents "${_tilelang_z3_contents}")
        set(_tilelang_z3_changed TRUE)
      endif()
    endforeach()
    if(_tilelang_z3_changed)
      file(WRITE "${_tilelang_z3_prover_src}" "${_tilelang_z3_contents}")
      message(STATUS "Applied z3 exception-catch patch via CMake rewrite")
    endif()
  endif()

  # Post-condition: the marker must be present after application, otherwise
  # the build would silently produce an unfixed TVM (the worst outcome).
  file(READ "${_tilelang_z3_prover_src}" _tilelang_z3_contents)
  string(FIND "${_tilelang_z3_contents}" "${_tilelang_z3_marker}" _tilelang_z3_marker_pos)
  if(_tilelang_z3_marker_pos EQUAL -1)
    message(FATAL_ERROR
      "The z3 exception-catch patch was applied but the marker "
      "'${_tilelang_z3_marker}' is still missing from "
      "${_tilelang_z3_prover_src}. The TVM sources do not match the patch "
      "base (3a10c4d8). Restore the file (e.g. `git -C 3rdparty/tvm "
      "checkout -- src/target/z3/z3_prover_on.cc`) and re-run CMake.")
  endif()
endif()
