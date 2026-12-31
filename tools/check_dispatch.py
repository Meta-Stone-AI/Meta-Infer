"""Detect function-local names shadowing another model's global or closure."""

import ast
import symtable


class Project(ast.NodeTransformer):
    def __init__(self, hy4, prefill):
        self.flags = {"_mi_hy4": hy4, "_mi_prefill": prefill}

    def visit_If(self, node):
        test = node.test
        negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        name = test.operand if negated else test
        self.generic_visit(node)
        if isinstance(name, ast.Name) and name.id in self.flags:
            return node.body if self.flags[name.id] != negated else node.orelse
        return node


def functions(source):
    result = {}

    def collect(table, parent):
        for child in table.get_children():
            path = parent + "." + child.get_name()
            if child.get_type() == "function" and child.get_name() not in {
                "listcomp",
                "genexpr",
                "setcomp",
                "dictcomp",
                "lambda",
            }:
                result.setdefault(path, []).append(child)
            collect(child, path)

    collect(symtable.symtable(source, "<dispatch>", "exec"), "")
    return result


def check_dispatch(source, filename):
    """Projection alone misses imports made local by another branch."""
    if "_mi_hy4" not in source and "_mi_prefill" not in source:
        return
    actual = functions(source)
    for hy4, prefill in [(True, True), (True, False), (False, True), (False, False)]:
        tree = Project(hy4, prefill).visit(ast.parse(source))
        # Removing the only branch can leave an empty block.
        for node in ast.walk(tree):
            if isinstance(getattr(node, "body", None), list) and not node.body:
                node.body = [ast.Pass()]
        for path, tables in functions(ast.unparse(tree)).items():
            for table in tables:
                for symbol in table.get_symbols():
                    if symbol.is_local() or not symbol.is_referenced():
                        continue
                    name = symbol.get_name()
                    scopes = [t for t in actual.get(path, ()) if name in t.get_identifiers()]
                    if scopes and all(t.lookup(name).is_local() for t in scopes):
                        raise ValueError(f"{filename} {path}: {name} shadowed by another role")
