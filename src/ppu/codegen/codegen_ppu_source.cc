#include "codegen_ppu.h"
#include "codegen_ppu_utils.h"
#include "config.h"
#include "ppu/op/builtin.h"
#include "support/check.h"
#include "transform/common/attr.h"

#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>

namespace tvm {
namespace codegen {

using ppu::CodeGenTileLangPPU;

static PrimExpr SelectStreamDeviceType(const ffi::Array<tirx::Var> &tensors,
                                       const tirx::Var &packed_args,
                                       int anchor_index) {
  using namespace tirx;
  auto get_field = [](DataType dtype, const PrimExpr &ptr, int index,
                      int field) {
    return Call(dtype, builtin::tvm_struct_get(),
                {ptr, Integer(index), Integer(field)});
  };
  auto has_cuda_tag = [&](const PrimExpr &tensor) {
    return get_field(DataType::Int(32), tensor, 0,
                     builtin::kDLTensorDeviceType) == kDLCUDA;
  };

  PrimExpr has_cuda = Bool(false);
  for (const auto &tensor : tensors) {
    PrimExpr is_null = Call(DataType::Bool(), builtin::isnullptr(), {tensor});
    has_cuda = has_cuda ||
               if_then_else(is_null, Bool(false), has_cuda_tag(tensor));
  }
  if (anchor_index >= 0) {
    // The packed entry has already validated the anchor as a non-null Tensor.
    PrimExpr object = get_field(DataType::Handle(), packed_args, anchor_index,
                                builtin::kTVMFFIAnyUnionValue);
    PrimExpr tensor = Call(
        DataType::Handle(), builtin::handle_add_byte_offset(),
        {object, IntImm(DataType::Int(64), sizeof(TVMFFIObject))});
    has_cuda = has_cuda || has_cuda_tag(tensor);
  }
  return Select(has_cuda, IntImm(DataType::Int(32), kDLCUDA),
                IntImm(DataType::Int(32), kDLPPU));
}

ffi::Module BuildTileLangPPUWithoutCompile(IRModule mod, Target target) {
  auto ctx = tvm::transform::PassContext::Current();
  if (ctx->config.count(tl::kPpuD2DDispatchPingPong) ||
      ctx->config.count(tl::kPpuOneBatchPerCE) ||
      ctx->config.count(tl::kPpuTbPerCu)) {
    TVM_FFI_THROW(ValueError)
        << "PPU dispatch options require device compilation with "
           "execution_backend='tvm_ffi'";
  }
  bool output_ssa = false;
  CodeGenTileLangPPU cg;
  cg.Init(output_ssa);
  cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());

  ValidateUniqueDeviceGlobalSymbols(mod);
  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_ppu_validate")) {
    (*f)(mod, target);
  }

  for (auto kv : mod->functions) {
    ICHECK(kv.second->IsInstance<PrimFuncNode>())
        << "CodeGenTileLangPPU: Can only take PrimFunc";
    auto gvar = Downcast<GlobalVar>(kv.first);
    auto f = Downcast<PrimFunc>(kv.second);
    auto calling_conv = f->GetAttr<Integer>(tvm::attr::kCallingConv);
    ICHECK(calling_conv == CallingConv::kDeviceKernelLaunch);
    cg.AddFunction(gvar, f);
  }

  std::string code = cg.Finish();
  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_ppu_postproc")) {
    code = (*f)(code, target).cast<std::string>();
  }

  return CSourceModuleCreate(code, "ppu", ffi::Array<ffi::String>());
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("target.build.tilelang_ppu_without_compile",
           BuildTileLangPPUWithoutCompile)
      .def("tl.ppu.SelectStreamDeviceType", SelectStreamDeviceType);
}

} // namespace codegen
} // namespace tvm
