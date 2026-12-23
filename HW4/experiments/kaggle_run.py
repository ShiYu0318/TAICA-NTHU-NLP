import ast
import pipeline as P

# Qwen3-8B is the third reasoning candidate.
P.MODELS = {
    "qwen":  P.MODELS["qwen"],
    "mimo":  P.MODELS["mimo"],
    "qwen3": dict(P.THINK, model=["Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"], shots=3),
    "coder": P.MODELS["coder"],
    "qwen0": P.MODELS["qwen0"],
}

def drop_tests(source):
    """Remove top-level asserts, prints and main blocks that a model adds after its function."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return source
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Try)
    tree.body = [n for n in tree.body if isinstance(n, keep)]
    return ast.unparse(tree)+"\n"

extract = P.programs
P.programs = lambda rows, texts: [drop_tests(s) for s in extract(rows, texts)]

P.solve(10.5)
