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

# --- Patch 5: tvm arith/z3 — lazy Z3 materialization + exception-catch guards ---
# Root cause (perf): Z3Prover::Impl used to create a full Z3 solver in its
# constructor. The PPU LayoutInference pass creates hundreds of scratch
# arith::Analyzer objects per kernel, so every FA config compile paid
# hundreds of Z3 solver initializations (~30s in tl.ppu.LayoutInference
# alone). The fix ports tile-ai/tvm 907a88c87 (cumulative effect of PRs #62
# scoped contexts, #68 lazy materialization, #69 private context) onto the
# v0.1.12 tvm base 3a10c4d8: Bind/EnterConstraint only journal their
# arguments, and the solver is created on first CanProve, replaying the
# journal. Analyzers that never reach the Z3 fallback pay no Z3 cost.
#
# The same patch also re-applies the former 0001-z3-exception-catch.patch
# on the lazy structure: Z3 can throw recoverable resource exceptions
# (nlsat "max. memory exceeded", upstream issue Z3Prover/z3#7822) under
# concurrent autotuning. CanProve / EnterConstraint / Bind(value) /
# Bind(range) / GetModel / CountSatisfyingValues swallow z3::exception with
# conservative fallbacks (unprovable / skipped scope / unbound var / empty
# model / -1), and ApplyConstraint balances the solver stack before
# rethrowing into the journal rollback path.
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
#   * Tools: patch(1) first, then `git apply`. The former CMake-native
#     string-rewrite fallback is gone: the combined patch spans four files
#     (~500 changed lines) and cannot be mirrored hunk-by-hunk in CMake
#     string literals. Build hosts without patch(1) and git are unsupported.
set(_tilelang_z3_prover_src "${TVM_SOURCE}/src/target/z3/z3_prover_on.cc")
set(_tilelang_z3_patch_file
  "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/patches/tvm/0001-z3-lazy-materialize-and-exception-catch.patch")
set(_tilelang_z3_marker "z3 exception swallowed, returning unprovable")

if(NOT EXISTS "${_tilelang_z3_prover_src}")
  message(FATAL_ERROR
    "Cannot apply the z3 lazy-materialize patch: "
    "${_tilelang_z3_prover_src} does not exist. The TVM checkout looks "
    "incomplete; run `git submodule update --init --recursive` and re-run "
    "CMake.")
endif()
if(NOT EXISTS "${_tilelang_z3_patch_file}")
  message(FATAL_ERROR
    "Cannot apply the z3 lazy-materialize patch: patch file "
    "${_tilelang_z3_patch_file} is missing from the source tree.")
endif()

file(READ "${_tilelang_z3_prover_src}" _tilelang_z3_contents)
string(FIND "${_tilelang_z3_contents}" "${_tilelang_z3_marker}" _tilelang_z3_marker_pos)

if(NOT _tilelang_z3_marker_pos EQUAL -1)
  message(STATUS
    "z3 lazy-materialize patch already applied to ${_tilelang_z3_prover_src}; "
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
        "Applied z3 lazy-materialize patch via ${TILELANG_PATCH_EXECUTABLE}")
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
        message(STATUS "Applied z3 lazy-materialize patch via git apply")
      endif()
    endif()
  endif()

  if(NOT _tilelang_z3_applied)
    message(FATAL_ERROR
      "Cannot apply the z3 lazy-materialize patch to ${TVM_SOURCE}: neither "
      "patch(1) nor git apply succeeded (or neither tool is available). The "
      "TVM sources do not match the patch base (3a10c4d8); inspect the "
      "submodule for .rej/.orig leftovers, restore it (`git -C 3rdparty/tvm "
      "checkout -- .`), and re-run CMake.")
  endif()

  # Post-condition: the marker must be present after application, otherwise
  # the build would silently produce an unfixed TVM (the worst outcome).
  file(READ "${_tilelang_z3_prover_src}" _tilelang_z3_contents)
  string(FIND "${_tilelang_z3_contents}" "${_tilelang_z3_marker}" _tilelang_z3_marker_pos)
  if(_tilelang_z3_marker_pos EQUAL -1)
    message(FATAL_ERROR
      "The z3 lazy-materialize patch was applied but the marker "
      "'${_tilelang_z3_marker}' is still missing from "
      "${_tilelang_z3_prover_src}. The TVM sources do not match the patch "
      "base (3a10c4d8). Restore the submodule (e.g. `git -C 3rdparty/tvm "
      "checkout -- .`) and re-run CMake.")
  endif()
endif()
