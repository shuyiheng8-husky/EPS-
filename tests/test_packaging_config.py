"""打包配置回归：源码环境正常不代表裁剪后的安装包也能启动。"""
import ast
from pathlib import Path


def test_scipy_runtime_modules_are_not_excluded():
    spec = Path(__file__).resolve().parents[1] / "EPS数据分析.spec"
    tree = ast.parse(spec.read_text(encoding="utf-8"), filename=str(spec))
    analysis = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Analysis"
    )
    keyword = next(item for item in analysis.keywords if item.arg == "excludes")
    excluded_node = keyword.value
    if isinstance(excluded_node, ast.Name):
        assignment = next(
            node for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == excluded_node.id for target in node.targets)
        )
        excluded_node = assignment.value
    excluded = {
        item.value for item in excluded_node.elts
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    }
    allowed = {"scipy.datasets", "scipy.tests"}
    forbidden = sorted(
        name for name in excluded
        if name.startswith("scipy.") and name not in allowed
    )
    assert not forbidden, f"SciPy 子模块存在内部依赖，不能手工排除：{forbidden}"
