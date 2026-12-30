"""Regression tests for PPU SDK 2.2/2.3 header and builtin compatibility."""

import importlib
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import torch

import tilelang
import tilelang.contrib.hgcc as hgcc
import tilelang.contrib.hgrtc as hgrtc
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.jit.adapter.libgen import LibraryGenerator
from tvm.target import Target

# Every builtin dispatch macro defined in src/tl_templates/ppu/api_builtin.h:
# (macro_name, sdk_2_3_builtin, sdk_2_2_builtin, arity)
_BUILTIN_DISPATCH_TABLE = (
    ("TL_PPU_BF162FLOAT", "__hg_bfloat162float", "__bfloat162float", 1),
    ("TL_PPU_BF1622FLOAT2", "__hg_bfloat1622float2", "__bfloat1622float2", 1),
    ("TL_PPU_BF162BF162", "__hg_bfloat162bfloat162", "__bfloat162bfloat162", 1),
    ("TL_PPU_BF16_AS_SHORT", "__hg_bfloat16_as_short", "__bfloat16_as_short", 1),
    ("TL_PPU_BF16_AS_USHORT", "__hg_bfloat16_as_ushort", "__bfloat16_as_ushort", 1),
    ("TL_PPU_SHORT_AS_BF16", "__hg_short_as_bfloat16", "__short_as_bfloat16", 1),
    ("TL_PPU_USHORT_AS_BF16", "__hg_ushort_as_bfloat16", "__ushort_as_bfloat16", 1),
    ("TL_PPU_DOUBLE2BF16", "__hg_double2bfloat16", "__double2bfloat16", 1),
    ("TL_PPU_FLOAT2BF16", "__hg_float2bfloat16", "__float2bfloat16", 1),
    ("TL_PPU_FLOAT2BF16_RN", "__hg_float2bfloat16_rn", "__float2bfloat16_rn", 1),
    ("TL_PPU_FLOAT2BF16_RD", "__hg_float2bfloat16_rd", "__float2bfloat16_rd", 1),
    ("TL_PPU_FLOAT2BF16_RU", "__hg_float2bfloat16_ru", "__float2bfloat16_ru", 1),
    ("TL_PPU_FLOAT2BF16_RZ", "__hg_float2bfloat16_rz", "__float2bfloat16_rz", 1),
    ("TL_PPU_FLOAT2BF162_RN", "__hg_float2bfloat162_rn", "__float2bfloat162_rn", 1),
    ("TL_PPU_FLOAT22BF162_RN", "__hg_float22bfloat162_rn", "__float22bfloat162_rn", 1),
    ("TL_PPU_FLOATS2BF162_RN", "__hg_floats2bfloat162_rn", "__floats2bfloat162_rn", 2),
    ("TL_PPU_LL2BF16_RN", "__hg_ll2bfloat16_rn", "__ll2bfloat16_rn", 1),
    ("TL_PPU_ULL2BF16_RN", "__hg_ull2bfloat16_rn", "__ull2bfloat16_rn", 1),
    ("TL_PPU_HALVES2BF162", "__hg_halves2bfloat162", "__halves2bfloat162", 2),
    ("TL_PPU_LOW2BF16", "__hg_low2bfloat16", "__low2bfloat16", 1),
    ("TL_PPU_HIGH2BF16", "__hg_high2bfloat16", "__high2bfloat16", 1),
    ("TL_PPU_LOW2BF162", "__hg_low2bfloat162", "__low2bfloat162", 1),
    ("TL_PPU_HIGH2BF162", "__hg_high2bfloat162", "__high2bfloat162", 1),
    ("TL_PPU_LOWS2BF162", "__hg_lows2bfloat162", "__lows2bfloat162", 2),
    ("TL_PPU_HIGHS2BF162", "__hg_highs2bfloat162", "__highs2bfloat162", 2),
    ("TL_PPU_MAKE_BF162", "__hg_make_bfloat162", "make_bfloat162", 2),
    ("TL_PPU_MBARRIER_INIT", "__hggc_mbarrier_init", "__mbarrier_init", 2),
    ("TL_PPU_MBARRIER_INVAL", "__hggc_mbarrier_inval", "__mbarrier_inval", 1),
    ("TL_PPU_MBARRIER_ARRIVE", "__hggc_mbarrier_arrive", "__mbarrier_arrive", 1),
    ("TL_PPU_MBARRIER_ARRIVE_AND_DROP", "__hggc_mbarrier_arrive_and_drop", "__mbarrier_arrive_and_drop", 1),
    ("TL_PPU_MBARRIER_TEST_WAIT", "__hggc_mbarrier_test_wait", "__mbarrier_test_wait", 2),
    ("TL_PPU_MBARRIER_TEST_WAIT_PARITY", "__hggc_mbarrier_test_wait_parity", "__mbarrier_test_wait_parity", 2),
    ("TL_PPU_MBARRIER_TRY_WAIT", "__hggc_mbarrier_try_wait", "__mbarrier_try_wait", 2),
    ("TL_PPU_MBARRIER_TRY_WAIT_PARITY", "__hggc_mbarrier_try_wait_parity", "__mbarrier_try_wait_parity", 2),
    ("TL_PPU_MBARRIER_MAXIMUM_COUNT", "__hggc_mbarrier_maximum_count", "__mbarrier_maximum_count", 1),
    ("TL_PPU_MBARRIER_TOKEN_PENDING_COUNT", "__hggc_mbarrier_token_pending_count", "__mbarrier_token_pending_count", 1),
    ("TL_PPU_PIPELINE_ARRIVE_ON", "__hggc_pipeline_arrive_on", "__pipeline_arrive_on", 1),
    ("TL_PPU_PIPELINE_COMMIT", "__hggc_pipeline_commit", "__pipeline_commit", 0),
    ("TL_PPU_PIPELINE_MEMCPY_ASYNC", "__hggc_pipeline_memcpy_async", "__pipeline_memcpy_async", 3),
    ("TL_PPU_PIPELINE_WAIT_PRIOR", "__hggc_pipeline_wait_prior", "__pipeline_wait_prior", 1),
)


def _find_cpp_compiler() -> str:
    for candidate in ("c++", "g++", "clang++"):
        compiler = shutil.which(candidate)
        if compiler:
            return compiler
    pytest.skip("No host C++ compiler found for preprocessing/syntax checks")


def _clean_cpp_env() -> dict[str, str]:
    """Return an environment stripped of compiler include-path overrides."""
    return {k: v for k, v in os.environ.items() if k not in {"CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "OBJC_INCLUDE_PATH"}}


def _template_root() -> Path:
    env_mod = importlib.import_module("tilelang.env")
    if env_mod.TILELANG_TEMPLATE_PATH:
        return Path(env_mod.TILELANG_TEMPLATE_PATH)
    return Path(__file__).resolve().parents[4] / "src"


def _write_fake_sdk_tree(sdk_dir: Path, *, use_sail_layout: bool) -> None:
    """Create minimal synthetic SDK 2.2 or 2.3 headers for host C++ checks."""
    sdk_tag = 23 if use_sail_layout else 22
    prefix = "hggc_" if use_sail_layout else ""
    for stem, macro in (
        ("driver_types.h", "TL_FAKE_DRIVER_TYPES_SDK"),
        ("host_defines.h", "TL_FAKE_HOST_DEFINES_SDK"),
        ("vector_types.h", "TL_FAKE_VECTOR_TYPES_SDK"),
        ("vector_functions.h", "TL_FAKE_VECTOR_FUNCTIONS_SDK"),
    ):
        (sdk_dir / f"{prefix}{stem}").write_text(f"#pragma once\n#define {macro} {sdk_tag}\n", encoding="utf-8")

    cg_body = (
        f"struct grid_group {{\n"
        f"  constexpr bool is_valid() const {{ return true; }}\n"
        f"  void sync() const {{}}\n"
        f"}};\n"
        f"inline constexpr grid_group this_grid() {{ return grid_group{{}}; }}\n"
        f"inline constexpr int sdk_marker() {{ return {sdk_tag}; }}\n"
        f"namespace _hcg_impl {{\n"
        f"struct ws {{ unsigned int sync_flag; }};\n"
        f"inline ws *get_grid_ws_ptr() {{ static ws w{{0}}; return &w; }}\n"
        f"}} // namespace _hcg_impl\n"
    )
    if use_sail_layout:
        sail_dir = sdk_dir / "sail"
        sail_dir.mkdir(parents=True, exist_ok=True)
        (sail_dir / "cooperative_groups.h").write_text(
            f"#pragma once\nnamespace sail {{ namespace cooperative_groups {{\n{cg_body}\n}} }}\n",
            encoding="utf-8",
        )
    else:
        (sdk_dir / "cooperative_groups.h").write_text(
            f"#pragma once\nnamespace cooperative_groups {{\n{cg_body}\n}}\n",
            encoding="utf-8",
        )

    hggc_dir = sdk_dir / "hggc"
    hggc_dir.mkdir(parents=True, exist_ok=True)
    (hggc_dir / "atomic").write_text(
        "#pragma once\n"
        "namespace hggc {\n"
        "enum memory_order { memory_order_acquire, memory_order_release };\n"
        "struct thread_scope_device {};\n"
        "template <typename T, typename Scope>\n"
        "struct atomic_ref {\n"
        "  T &ref;\n"
        "  explicit atomic_ref(T &r) : ref(r) {}\n"
        "  T fetch_add(T v, memory_order) { T old = ref; ref += v; return old; }\n"
        "  T load(memory_order) const { return ref; }\n"
        "};\n"
        "} // namespace hggc\n",
        encoding="utf-8",
    )


def _write_fake_rtc_std_tree(sdk_dir: Path) -> None:
    """Create minimal fake <hggc/std/*> headers without including host <cstdint>."""
    std_dir = sdk_dir / "hggc" / "std"
    std_dir.mkdir(parents=True, exist_ok=True)
    (std_dir / "cstdint").write_text(
        "#pragma once\nnamespace hggc { namespace std { using uintptr_t = decltype(sizeof(0)); } }\n",
        encoding="utf-8",
    )
    (std_dir / "limits").write_text(
        "#pragma once\nnamespace hggc { namespace std { template <typename T> struct numeric_limits {}; } }\n",
        encoding="utf-8",
    )
    (std_dir / "type_traits").write_text(
        "#pragma once\n"
        "namespace hggc { namespace std {\n"
        "template <bool B, typename T, typename F> struct conditional { using type = T; };\n"
        "template <typename T, typename F> struct conditional<false, T, F> { using type = F; };\n"
        "template <bool B, typename T, typename F> using conditional_t = typename conditional<B, T, F>::type;\n"
        "template <typename T, unsigned N = 0> inline constexpr unsigned extent_v = N;\n"
        "template <typename T, T V> struct integral_constant { static constexpr T value = V; };\n"
        "template <typename T> inline constexpr bool is_arithmetic_v = false;\n"
        "template <typename T> inline constexpr bool is_integral_v = false;\n"
        "template <typename T> inline constexpr bool is_pointer_v = false;\n"
        "template <typename T, typename U> inline constexpr bool is_same_v = false;\n"
        "template <typename T> inline constexpr bool is_void_v = false;\n"
        "template <typename T> struct remove_extent { using type = T; };\n"
        "template <typename T> using remove_extent_t = typename remove_extent<T>::type;\n"
        "} }\n",
        encoding="utf-8",
    )
    (std_dir / "utility").write_text(
        "#pragma once\n"
        "namespace hggc { namespace std {\n"
        "template <unsigned long... I> struct index_sequence {};\n"
        "template <unsigned long N> using make_index_sequence = index_sequence<N>;\n"
        "} }\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("mode", "extra_defines", "use_sail_layout", "expected_legacy"),
    [
        ("sdk_2_2", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=2"], False, 1),
        ("sdk_2_3", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=3"], True, 0),
        ("sdk_3_0", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=3", "-D__HGGCCC_VER_MINOR__=0"], True, 0),
        ("host_has_include_sail", [], True, 0),
        ("host_without_sail_header", [], False, 1),
    ],
)
def test_ppu_sdk_version_selection_and_dispatch_wrappers(
    tmp_path: Path,
    mode: str,
    extra_defines: list[str],
    use_sail_layout: bool,
    expected_legacy: int,
):
    """Preprocess and compile api_builtin.h, cooperative_groups_compat.h, and grid_sync.h across SDK 2.2/2.3."""
    compiler = _find_cpp_compiler()
    template_root = _template_root()
    fake_sdk = tmp_path / f"fake_sdk_{mode}"
    fake_sdk.mkdir(parents=True)
    _write_fake_sdk_tree(fake_sdk, use_sail_layout=use_sail_layout)

    expected_sdk_tag = 22 if expected_legacy else 23

    # 1. Preprocessing check: verify exact macro expansion for all 40 dispatch wrappers.
    preprocess_lines = [
        "#include <tl_templates/ppu/api_builtin.h>",
        "LEGACY_FLAG = TL_PPU_USE_LEGACY_SDK_API;",
    ]
    for macro, _modern, _legacy, arity in _BUILTIN_DISPATCH_TABLE:
        args = ", ".join(f"arg{i}" for i in range(arity))
        preprocess_lines.append(f"PROBE_{macro} = {macro}({args});")
    preprocess_src = tmp_path / f"preprocess_{mode}.cc"
    preprocess_src.write_text("\n".join(preprocess_lines) + "\n", encoding="utf-8")

    clean_env = _clean_cpp_env()

    pre_cmd = [
        compiler,
        "-std=c++17",
        "-nostdinc",
        "-nostdinc++",
        "-E",
        "-P",
        f"-I{template_root}",
        f"-I{fake_sdk}",
        *extra_defines,
        str(preprocess_src),
    ]
    pre_res = subprocess.run(pre_cmd, check=False, capture_output=True, text=True, env=clean_env)
    assert pre_res.returncode == 0, pre_res.stderr
    assert f"LEGACY_FLAG = {expected_legacy};" in pre_res.stdout

    # When __HGGCCC_VER_* macros are set, they must take precedence over __has_include.
    if extra_defines:
        opposite_sdk = tmp_path / f"fake_sdk_opposite_{mode}"
        opposite_sdk.mkdir(parents=True)
        _write_fake_sdk_tree(opposite_sdk, use_sail_layout=not use_sail_layout)
        opp_cmd = [
            compiler,
            "-std=c++17",
            "-nostdinc",
            "-nostdinc++",
            "-E",
            "-P",
            f"-I{template_root}",
            f"-I{opposite_sdk}",
            *extra_defines,
            str(preprocess_src),
        ]
        opp_res = subprocess.run(opp_cmd, check=False, capture_output=True, text=True, env=clean_env)
        assert opp_res.returncode == 0, opp_res.stderr
        assert f"LEGACY_FLAG = {expected_legacy};" in opp_res.stdout

    for macro, modern_builtin, legacy_builtin, arity in _BUILTIN_DISPATCH_TABLE:
        args = ", ".join(f"arg{i}" for i in range(arity))
        expected_builtin = legacy_builtin if expected_legacy else modern_builtin
        forbidden_builtin = modern_builtin if expected_legacy else legacy_builtin
        assert f"PROBE_{macro} = {expected_builtin}({args});" in pre_res.stdout
        assert f"PROBE_{macro} = {forbidden_builtin}(" not in pre_res.stdout

    # 2. Syntax-only compile check against SDK-exclusive declarations (opposite-SDK names omitted).
    stub_decls = []
    wrapper_calls = []
    for macro, modern_builtin, legacy_builtin, arity in _BUILTIN_DISPATCH_TABLE:
        expected_builtin = legacy_builtin if expected_legacy else modern_builtin
        stub_decls.append(f"template <typename... Args> inline int {expected_builtin}(Args...) {{ return 0; }}")
        args = ", ".join(str(i) for i in range(arity))
        wrapper_calls.append(f"  acc += {macro}({args});")

    compile_src = tmp_path / f"compile_{mode}.cc"
    compile_src.write_text(
        "\n".join(
            [
                "#define __device__",
                "#define __forceinline__ inline",
                "struct dim3_stub { unsigned int x, y, z; };",
                "inline constexpr dim3_stub threadIdx{0, 0, 0};",
                "inline constexpr dim3_stub blockIdx{0, 0, 0};",
                "inline constexpr dim3_stub gridDim{1, 1, 1};",
                "inline void __trap() {}",
                "inline void __barrier_sync(int) {}",
                "#include <tl_templates/ppu/api_builtin.h>",
                f"static_assert(TL_PPU_USE_LEGACY_SDK_API == {expected_legacy});",
                "#include TL_PPU_DRIVER_TYPES_HEADER",
                "#include TL_PPU_HOST_DEFINES_HEADER",
                "#include TL_PPU_VECTOR_TYPES_HEADER",
                "#include TL_PPU_VECTOR_FUNCTIONS_HEADER",
                f"static_assert(TL_FAKE_DRIVER_TYPES_SDK == {expected_sdk_tag});",
                f"static_assert(TL_FAKE_HOST_DEFINES_SDK == {expected_sdk_tag});",
                f"static_assert(TL_FAKE_VECTOR_TYPES_SDK == {expected_sdk_tag});",
                f"static_assert(TL_FAKE_VECTOR_FUNCTIONS_SDK == {expected_sdk_tag});",
                "#include <tl_templates/ppu/cooperative_groups_compat.h>",
                f"static_assert(sail::cooperative_groups::sdk_marker() == {expected_sdk_tag});",
                "#include <tl_templates/ppu/grid_sync.h>",
                *stub_decls,
                "int exercise_wrappers() {",
                "  int acc = 0;",
                *wrapper_calls,
                "  tl::sync_grid();",
                "  return acc;",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for grid_sync_defines in (["-D_HCG_VER=1001", "-D_HCG_ABI_VER=1"], ["-D_HCG_ABI_VER=2"]):
        comp_cmd = [
            compiler,
            "-std=c++17",
            "-nostdinc",
            "-nostdinc++",
            "-fsyntax-only",
            f"-I{template_root}",
            f"-I{fake_sdk}",
            *extra_defines,
            *grid_sync_defines,
            str(compile_src),
        ]
        comp_res = subprocess.run(comp_cmd, check=False, capture_output=True, text=True, env=clean_env)
        assert comp_res.returncode == 0, f"{mode} {grid_sync_defines} failed:\n{comp_res.stderr}"


@pytest.mark.parametrize(
    ("mode", "sdk_defines", "use_sail_layout"),
    [
        ("sdk_2_2", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=2"], False),
        ("sdk_2_3", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=3"], True),
    ],
)
def test_ppu_cooperative_groups_compat_rtc_std_self_contained(
    tmp_path: Path,
    mode: str,
    sdk_defines: list[str],
    use_sail_layout: bool,
):
    """Including cooperative_groups_compat.h directly under __HGGCCC_RTC__ supplies ::uintptr_t via rtc_std.h."""
    compiler = _find_cpp_compiler()
    template_root = _template_root()
    fake_sdk = tmp_path / f"fake_rtc_sdk_{mode}"
    fake_sdk.mkdir(parents=True)
    _write_fake_rtc_std_tree(fake_sdk)

    cg_content = (
        "#pragma once\n"
        + ("namespace sail { namespace cooperative_groups {\n" if use_sail_layout else "namespace cooperative_groups {\n")
        + "inline ::uintptr_t ptr_to_int(const void *p) { return reinterpret_cast<::uintptr_t>(p); }\n"
        + ("} }\n" if use_sail_layout else "}\n")
    )
    if use_sail_layout:
        (fake_sdk / "sail").mkdir(parents=True, exist_ok=True)
        (fake_sdk / "sail" / "cooperative_groups.h").write_text(cg_content, encoding="utf-8")
    else:
        (fake_sdk / "cooperative_groups.h").write_text(cg_content, encoding="utf-8")

    tu = tmp_path / f"direct_cg_{mode}.cc"
    tu.write_text(
        "#include <tl_templates/ppu/cooperative_groups_compat.h>\n"
        "::uintptr_t probe(const void *p) { return sail::cooperative_groups::ptr_to_int(p); }\n",
        encoding="utf-8",
    )

    cmd = [
        compiler,
        "-std=c++17",
        "-nostdinc",
        "-nostdinc++",
        "-fsyntax-only",
        "-D__HGGCCC_RTC__=1",
        f"-I{template_root}",
        f"-I{fake_sdk}",
        *sdk_defines,
        str(tu),
    ]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True, env=_clean_cpp_env())
    assert res.returncode == 0, f"Direct RTC include failed for {mode}:\n{res.stderr}"


@tilelang.testing.requires_ppu
def test_ppu_cooperative_groups_compat_direct_hgrtc_compile():
    """Direct hgrtc.compile_ppu consumers can include cooperative_groups_compat.h standalone."""
    if not hgrtc.is_hgrtc_available():
        pytest.skip("hgrtc is not available in this PPU SDK environment")
    binary = hgrtc.compile_ppu(
        "#include <tl_templates/ppu/cooperative_groups_compat.h>\n"
        "namespace _tl_cg_probe = sail::cooperative_groups;\n"
        'extern "C" __global__ void noop() {}\n',
        target=Target("ppu"),
    )
    assert len(binary) > 0


def test_ppu_compile_commands_omit_sail_include(tmp_path: Path, monkeypatch):
    """PPU compile drivers include targets/x86_64-linux/include without include/sail."""
    fake_sdk = tmp_path / "fake_ppu_sdk"
    fake_inc = fake_sdk / "targets" / "x86_64-linux" / "include"
    fake_sail_inc = fake_inc / "sail"
    fake_sail_inc.mkdir(parents=True)
    (fake_sdk / "include").mkdir(parents=True)
    (fake_sdk / "bin").mkdir(parents=True)
    fake_actlize = tmp_path / "fake_actlize"
    fake_actlize.mkdir()

    env_mod = importlib.import_module("tilelang.env")
    monkeypatch.setenv("PPU_SDK", str(fake_sdk))
    monkeypatch.setattr(hgcc, "get_target_compute_version", lambda _target=None: "mock")
    monkeypatch.setattr(hgcc, "get_target_arch", lambda _cv: "ppu_arch")
    monkeypatch.setattr(hgcc, "ACTLIZE_INCLUDE_DIR", str(fake_actlize))
    monkeypatch.setattr(hgrtc, "ACTLIZE_INCLUDE_DIR", str(fake_actlize))
    monkeypatch.setattr(env_mod, "ACTLIZE_INCLUDE_DIR", str(fake_actlize))

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"fake")
        stdout = "" if kwargs.get("text") else b""
        stderr = "" if kwargs.get("text") else b""
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(subprocess, "run", fake_run)

    target = Target("ppu")
    binary = hgcc.compile_ppu('extern "C" __global__ void noop() {}\n', target=target)
    assert binary == b"fake"

    libgen = LibraryGenerator(target)
    libgen.assign_pass_configs({})
    libgen.update_lib_code('extern "C" __global__ void noop() {}\n')
    try:
        libgen.compile_lib()
    finally:
        for path in (libgen.srcpath, libgen.libpath):
            if path and Path(path).exists():
                Path(path).unlink()

    hgrtc_opts = hgrtc.default_compile_options()

    assert len(captured_cmds) == 2
    expected_inc_flag = f"-I{fake_inc}"
    forbidden_sail_flag = f"-I{fake_sail_inc}"
    for cmd in (*captured_cmds, hgrtc_opts):
        assert expected_inc_flag in cmd
        assert forbidden_sail_flag not in cmd
        assert not any(arg.replace("\\", "/").rstrip("/").endswith("/sail") for arg in cmd)


@tilelang.testing.requires_ppu
def test_ppu_scalar_bfloat16_atomic_add_sdk_compat():
    """Scalar float32 -> bfloat16 atomic add compiles via TL_PPU_FLOAT2BF16 and matches reference."""

    @T.prim_func
    def scalar_atomic_add(
        src: T.Tensor((1,), "float32"),
        dst: T.Tensor((1,), "bfloat16"),
    ):
        with T.Kernel(1, threads=1):
            T.atomic_add(dst[0], src[0])

    compiled_scalar = tilelang.compile(scalar_atomic_add, target="ppu")
    scalar_src = compiled_scalar.get_kernel_source()
    assert "#include <tl_templates/ppu/api_builtin.h>" in scalar_src
    assert "#include <tl_templates/ppu/atomic.h>" in scalar_src
    assert "AtomicAdd(" in scalar_src

    src_scalar = torch.tensor([2.5], dtype=torch.float32, device="cuda")
    dst_scalar = torch.tensor([1.0], dtype=torch.bfloat16, device="cuda")
    compiled_scalar(src_scalar, dst_scalar)
    torch.testing.assert_close(dst_scalar, torch.tensor([3.5], dtype=torch.bfloat16, device="cuda"), rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
