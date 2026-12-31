"""Check project names and regenerate the environment reference without importing an engine."""

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from metainfer.env import is_retired

REFERENCE = Path("docs/reference/environment-variables.md")
KEY = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*")
MODULE = re.compile(r"__init__|__main__|_?[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
RETIRED_PREFIX = re.compile(r"(?:^|[._-])(?:my|pr[0-9]+|v0[0-9]+)(?:[._-]|$)", re.I)
SOURCE_EXTENSIONS = {".py", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp"}


def read_registry(source):
    entries = [
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "PROJECT_KEYS" for t in node.targets)
    ]
    if len(entries) != 1 or not isinstance(entries[0], ast.Tuple):
        raise ValueError("Expected a single PROJECT_KEYS tuple in metainfer/env_names.py")
    known = set()
    for key in ast.literal_eval(entries[0]):
        if not isinstance(key, str) or not KEY.fullmatch(key) or not key.startswith("METAINFER_"):
            raise ValueError(f"Invalid project setting {key!r}")
        if key in known:
            raise ValueError(f"Duplicate project setting {key}")
        known.add(key)
    return known


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def profile_values(profiles, known):
    values = defaultdict(list)
    for model, profile in sorted(profiles.items()):
        for role, config in profile["roles"].items():
            scopes = {role: config["env"]}
            for rank, settings in config.get("rank_env", {}).items():
                scopes[f"{role}-{rank}"] = settings
            for name, settings in scopes.items():
                scope = f"{model}/{name}"
                for key, value in settings.items():
                    if is_retired(key):
                        raise ValueError(f"{scope}: use a registered METAINFER_ setting in place of {key}")
                    if not KEY.fullmatch(key) or not isinstance(value, str):
                        raise ValueError(f"{scope}: invalid environment entry {key!r}")
                    if key.startswith("METAINFER_") and key not in known:
                        raise ValueError(f"{scope}: unregistered project key {key}. Check PROJECT_KEYS")
                    values[key].append((scope, value))
    return values


def check_filename(path):
    if any(RETIRED_PREFIX.search(part) for part in path.parts):
        raise ValueError(f"Use descriptive snake_case in project source path {path}")
    # Directory names may be deployment paths or upstream package names.
    module = path.with_suffix("") if path.suffix == ".patch" else path
    if module.suffix.lower() in SOURCE_EXTENSIONS and not MODULE.fullmatch(module.stem):
        raise ValueError(f"Use descriptive snake_case in project source path {path}")


# Only annotate units and modes specified by the corresponding readers.
FORMATS = {
    "GLM54_SPARSE_MLA_TILE_CONFIG": "头数、块大小、流水级数、warp 数",
    "GLM54_SPARSE_MLA_MAX_RELATIVE_ERROR": "相对误差上限",
    "GLM54_SPARSE_MLA_CORRECTION": "整数",
    "GLM54_SPARSE_MLA_BLOCK_HEADS": "整数",
    "GLM54_REDUCE_SCATTER_GROUP_SIZE": "整数",
    "GLM54_PREFIX_REUSE_MIB": "整数，MiB",
    "GLM54_NVFP4_MOE_ROW_LIST": "逗号分隔的行数",
    "GLM54_GEMM_TILE8_STAGES": "整数",
    "GLM54_GEMM_TILE16_STAGES": "整数",
    "GLM54_ALL_REDUCE_GROUP_SIZE": "整数",
    "GLM_FLASH_B12X": "开关",
    "GLM_FLASH_DRAFT_FP8": "开关",
    "GLM_FLASH_KV_FP4": "开关",
    "GLM_FLASH_TP4_DRAFT_NVFP4": "开关",
    "MODEL": "配方标识",
    "ROLE": "进程角色",
    "KV_ROW_BYTES": "整数，字节/行",
    "HY4_ROUTER": "路由器名称",
    "USE_UNIFIED_RUNTIME": "开关",
    "STEP5_ARCHIVE": "tar.gz 文件",
    "INT8_ALL_REDUCE_MIN_MIB": "整数，MiB",
    "INT8_ALL_REDUCE_HIDDEN_SIZE": "整数，隐藏维度",
    "INT8_ALL_REDUCE_VARIANT": "实现名称",
    "QUANT_COMM_SITES": "off、all 或逗号分隔的站点",
    "QUANT_COMM_DTYPE": "fp8 或 int8",
    "QUANT_COMM_GROUP_SIZE": "整数，2 的幂且至少为 16",
    "QUANT_COMM_CHECK_INTERVAL": "整数，每 N 次非捕获调用检查一次，0 关闭",
    "QUANT_COMM_PRESERVE_RESIDUAL": "开关",
    "UNIBOOST_ALPHA_US_PER_TOKEN": "浮点数，微秒/token",
    "PARALLEL_PROMPT_ENCODE_IDS_ONLY": "开关",
    "PARALLEL_PROMPT_ENCODE_MAX_CHUNKS": "整数，块数",
    "GLM53_DCP_HANDOFF_SHARDS": "整数，分片数",
    "GLM53_DCP_VERIFY_INDEXER_ROWS_MODE": "off、check、on、audit 或 grouped",
    "GLM53_MOE_NUM_CHUNKS": "整数，块数",
    "GLM_FLASH_CP_FP8_REDUCE_SCATTER_BLOCK_COLS": "整数，列数",
    "HY4_DCP_MLA32_TILE": "逗号分隔的整数",
    "HY4_DECODE_BACKFILL_LIMIT": "整数，0–4",
    "HY4_DECODE_INDEX_ROW_SHARDING_MODE": "模式，支持 shadow 和 enabled",
    "HY4_IHC_DECODE_POLICY": "hpc、triton、mode 或 batch",
    "STEP5_EXPERT_BALANCE_HOME_ONLY": "开关",
    "STEP5_PREFILL_FP8_LAYER_CACHE_LIMIT": "整数，层数",
    "STEP5_FFN_GRAPH_CHECK_LEVEL": "整数，检查级别",
}


def value_format(key):
    name = key.removeprefix("METAINFER_")
    if name.startswith("HY41_FLASH_") and not name.endswith("_DIR"):
        if name.removeprefix("HY41_FLASH_") in {"LATENT", "OUTPUT", "PROJECTION_DTYPE"}:
            return "fp8 或 bf16"
        return "开关"
    if name in FORMATS:
        return FORMATS[name]
    if "_ENABLE_" in key:
        return "开关"
    if name.endswith("_DIR"):
        return "目录"
    if name.endswith(("_PATH", "_FILE")):
        return "文件路径"
    if name.endswith("_ROWS") or name.startswith("QUANT_COMM_MIN_ROWS_"):
        return "整数，行数"
    if name.endswith("_TOKENS"):
        return "整数，token 数"
    if name.endswith(("_MODE", "_TRANSPORT")):
        return "模式"
    if name.endswith(("_CHECK_LIMIT", "_CONFIG_ID")) or name.startswith("GLM53_SPARSE_MLA_PREFILL_"):
        return "整数"
    return "字符串"


def code(text):
    return "`" + text.replace("|", "\\|") + "`"


ENGLISH = {
    "相对误差上限": "Relative error limit",
    "逗号分隔的行数": "Comma-separated row counts",
    "头数、块大小、流水级数、warp 数": "Heads, block size, stages, warps",
    "开关": "Boolean",
    "fp8 或 bf16": "fp8 or bf16",
    "配方标识": "Profile ID",
    "进程角色": "Process role",
    "整数，字节/行": "Integer, bytes per row",
    "路由器名称": "Router name",
    "tar.gz 文件": "tar.gz archive",
    "整数，MiB": "Integer, MiB",
    "整数，隐藏维度": "Integer, hidden size",
    "实现名称": "Implementation name",
    "off、all 或逗号分隔的站点": "off, all, or comma-separated sites",
    "fp8 或 int8": "fp8 or int8",
    "整数，2 的幂且至少为 16": "Power of two ≥ 16",
    "整数，每 N 次非捕获调用检查一次，0 关闭": "Check every N calls outside graph capture, 0 disables checks",
    "浮点数，微秒/token": "Float, µs per token",
    "整数，块数": "Integer, blocks",
    "整数，分片数": "Integer, shards",
    "off、check、on、audit 或 grouped": "off, check, on, audit, or grouped",
    "整数，列数": "Integer, columns",
    "逗号分隔的整数": "Comma-separated integers",
    "整数，0–4": "Integer, 0–4",
    "模式，支持 shadow 和 enabled": "Mode, shadow or enabled",
    "hpc、triton、mode 或 batch": "hpc, triton, mode, or batch",
    "整数，层数": "Integer, layers",
    "整数，检查级别": "Integer, check level",
    "目录": "Directory",
    "文件路径": "File path",
    "整数，行数": "Integer, rows",
    "整数，token 数": "Integer, tokens",
    "模式": "Mode",
    "整数": "Integer",
    "字符串": "String",
    "启动与通用配置": "Launch settings",
    "构建与源码回放": "Build and source replay",
    "量化通信": "Quantized communication",
    "上游组件与系统环境": "Engine and system settings",
}


def render(profiles, project, paths, *, zh=False):
    values = profile_values(profiles, project)
    sections = defaultdict(list)
    upstream = "上游组件与系统环境"
    groups = {
        "GLM54_": "GLM-5.4",
        "GLM53_": "GLM-5.3",
        "GLM_FLASH_": "GLM-5.3 Flash",
        "HY4_": "HY4",
        "HY41_FLASH_": "HY4.1 Flash",
        "DSV41_": "DeepSeek V4.1 Flash",
        "STEP5_": "Step5",
    }
    for key in sorted(project | values.keys()):
        name = key.removeprefix("METAINFER_")
        if key not in project:
            section = upstream
        elif name.endswith(("_SOURCE_DIR", "_BUILD_DIR", "_ARCHIVE")):
            section = "构建与源码回放"
        elif name.startswith(("INT8_ALL_REDUCE_", "ENABLE_INT8_ALL_REDUCE", "QUANT_COMM_")):
            section = "量化通信"
        elif name == "HY4_ROUTER":
            section = "启动与通用配置"
        else:
            section = next(
                (title for prefix, title in groups.items() if name.startswith(prefix)), "启动与通用配置"
            )
        sections[section].append(key)

    switch = "[English](environment-variables.md) · [简体中文](environment-variables.zh-CN.md)"
    if zh:
        lines = [
            "# 环境变量参考",
            "",
            switch,
            "",
            "[文档首页](../README.zh-CN.md) · [依赖与离线回放](../getting-started/dependencies.zh-CN.md)",
            "",
            f"本页列出 {len(profiles)} 份[部署配方](../../models/README.zh-CN.md)使用的 {len(values)} 个环境变量，"
            f"并覆盖[项目注册表](../../metainfer/env_names.py)中的 {len(project)} 个设置。",
            "",
            "每行按配方和角色列出显式赋值。环境变量以字符串传递，类型列说明读取方式。未指定表示配方没有写入该键。运行时默认值见对应实现。",
            "",
            "[统一运行时](../../mi_runtime/__init__.py)设置 `METAINFER_MODEL`、`METAINFER_ROLE`，"
            "在模型声明 KV 行宽时设置 `METAINFER_KV_ROW_BYTES`。引擎适配器按部署方式调整缓存目录、网卡、设备和模型选项。"
            "用 [`--dry-run`](../deployment/routing.zh-CN.md) 查看启动计划中的 `env`。",
            "",
            "根据[启动器的合并规则](../../metainfer/env.py)，启动计划中的值优先于继承的环境，包括显式空字符串。",
            "",
        ]
    else:
        lines = [
            "# Environment variables",
            "",
            switch,
            "",
            "[Documentation](../README.md) · [Build dependencies](../getting-started/dependencies.md)",
            "",
            f"The {len(profiles)} [deployment profiles](../../models/README.md) set {len(values)} distinct environment variables. "
            f"This reference also covers all {len(project)} entries in the [project registry](../../metainfer/env_names.py).",
            "",
            "Each row shows explicit assignments by profile and role. Values are strings. The type column describes how the reader interprets them. "
            "An unspecified value means the profile leaves the setting to the runtime.",
            "",
            "The [runtime](../../mi_runtime/__init__.py) sets `METAINFER_MODEL` and `METAINFER_ROLE`. It also sets `METAINFER_KV_ROW_BYTES` "
            "when the model declares a KV row width. The engine adapter configures caches, network interfaces, devices, and model options. "
            "Run [`--dry-run`](../deployment/routing.md) to inspect the resulting `env`.",
            "",
            "The [launcher](../../metainfer/env.py) gives explicit values in the launch plan precedence over inherited variables, including empty strings.",
            "",
        ]
    lines.extend(
        [
            " · ".join(f"[{model}](../../{paths[model]})" for model in sorted(profiles)),
            "",
        ]
    )
    for section in ["启动与通用配置", "构建与源码回放", "量化通信", *groups.values(), upstream]:
        if not sections[section]:
            continue
        title = section if zh else ENGLISH.get(section, section)
        lines.extend([f"## {title}", ""])
        if section == upstream:
            lines.extend(
                [
                    "这些键沿用所属组件的原名，具体行为取决于组件版本和运行环境。"
                    if zh
                    else "These settings retain their upstream names. Behavior depends on the component version and runtime environment.",
                    "",
                ]
            )
        elif section == "量化通信":
            site = "../../patches/common/sglang/srt/distributed/device_communicators/quantized_collectives.py"
            intro = (
                f"同一通信组的各个 rank 应使用一致的站点和量化配置。站点行数阈值优先于通用阈值。[可选站点]({site})包括 "
                if zh
                else f"Use the same sites and quantization settings on every rank in a group. Per-site row thresholds override the global threshold. [Supported sites]({site}) include "
            )
            lines.extend(
                [
                    intro
                    + ("、" if zh else ", ").join(
                        code(x) for x in ("cp_ag", "cp_rs", "dp_ag", "dp_ag_partial", "dp_rs", "dp_slice")
                    )
                    + ("。" if zh else "."),
                    "",
                ]
            )
        columns = (
            ["变量", "类型或单位", "配方/角色与赋值"]
            if zh
            else ["Variable", "Type or unit", "Values by profile and role"]
        )
        if section == upstream:
            columns.pop(1)
        lines.extend(["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])
        for key in sections[section]:
            cells = [code(key)]
            if section != upstream:
                value = value_format(key)
                cells.append(value if zh else ENGLISH[value])
            cells.append(
                "<br>".join(f"{code(scope)} = {code(value)}" for scope, value in values.get(key, []))
                or ("未指定" if zh else "Unspecified")
            )
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(
        [
            "---",
            "",
            "修改配方或注册表后，从仓库根目录运行 `python3 tools/check_naming.py --write` 更新双语参考。运行 `python3 tools/check_naming.py` 检查同步状态。"
            if zh
            else "After changing a profile or registry entry, run `python3 tools/check_naming.py --write` from the repository root to regenerate both languages. Run `python3 tools/check_naming.py` to check for drift.",
            "",
        ]
    )
    return "\n".join(lines)


def check(root=ROOT, *, write=False):
    project = read_registry((root / "metainfer/env_names.py").read_text(encoding="utf-8"))
    files = sorted((root / "models").glob("*/profiles/*.json"))
    paths = {p.stem: p.relative_to(root).as_posix() for p in files}
    if len(paths) != len(files):
        raise ValueError("Duplicate profile ID")
    profiles = {
        p.stem: json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique_fields) for p in files
    }
    if not profiles:
        raise ValueError("No profiles found")
    for package in root.iterdir():
        if package.name.startswith(".") or package.name in {"dist", "site", "build", "__pycache__"}:
            continue
        if package.is_file():
            check_filename(package.relative_to(root))
        elif package.is_dir():
            for path in package.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    check_filename(path.relative_to(root))
    for zh, path in ((False, REFERENCE), (True, REFERENCE.with_suffix(".zh-CN.md"))):
        content = render(profiles, project, paths, zh=zh)
        doc = root / path
        if write:
            doc.write_text(content, encoding="utf-8")
        elif not doc.exists() or doc.read_text(encoding="utf-8") != content:
            raise ValueError(f"{path} is stale. Run python3 tools/check_naming.py --write")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update the generated environment reference")
    try:
        check(write=parser.parse_args().write)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
