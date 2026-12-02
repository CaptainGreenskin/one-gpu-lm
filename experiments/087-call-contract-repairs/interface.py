"""Map a declared JSON object to an existing Python or JavaScript function body."""
import ast
import re


IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")


def python_binding(source, keys):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve"]
    if len(entries) != 1:
        return None
    fn = entries[0]
    args = fn.args
    params = [a.arg for a in args.posonlyargs + args.args]
    lines = source.splitlines()
    if (fn.decorator_list or args.vararg or args.kwarg or args.kwonlyargs or args.defaults or not params
            or not re.fullmatch(r"def solve\([\w, ]+\):\s*", lines[fn.lineno - 1])
            or any(isinstance(n, ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="solve" for n in ast.walk(fn))):
        return None
    start = fn.body[0].lineno - 1
    indent = lines[start][:len(lines[start])-len(lines[start].lstrip())]
    if not indent:
        return None
    if len(params)>1 and set(params)==set(keys) and "data" not in params:
        if any(isinstance(n,ast.Name) and n.id=="data" for n in ast.walk(fn)):
            return None
        lines[fn.lineno - 1] = "def solve(data):"
        prefix = ", ".join(params) + " = " + ", ".join(f"data[{k!r}]" for k in params)
        return "named_parameters", lines, start, indent+prefix
    if len(params)!=1:
        return None
    arg=params[0]
    if len(keys)==1:
        for node in ast.walk(fn):
            if (isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id==arg
                    and isinstance(node.slice,ast.Constant) and isinstance(node.slice.value,str)):
                return None
            if (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                    and node.func.value.id==arg and node.func.attr in ("get","setdefault","pop") and node.args
                    and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str)):
                return None
        return "single_field",lines,start,indent+f"{arg} = {arg}[{keys[0]!r}]"
    for node in fn.body:
        if (isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],(ast.List,ast.Tuple))
                and isinstance(node.value,ast.Name) and node.value.id==arg):
            names=[x.id for x in node.targets[0].elts if isinstance(x,ast.Name)]
            if len(names)==len(node.targets[0].elts)==len(keys) and set(names)==set(keys):
                value=", ".join(f"{arg}[{k!r}]" for k in names)
                return "unpacked_fields",lines,start,indent+f"{arg} = ({value})"
    return None


def javascript_binding(source, keys):
    lines=source.splitlines()
    pattern=re.compile(r"^function solve\(([^()]*)\)\s*\{\s*$")
    matches=[(i,m) for i,line in enumerate(lines) if (m:=pattern.fullmatch(line))]
    if len(matches)!=1:
        return None
    i,m=matches[0]
    params=[s.strip() for s in m.group(1).split(",")]
    if not all(IDENTIFIER.fullmatch(s) for s in params):
        return None
    body="\n".join(lines[i+1:])
    if re.search(r"\bsolve\s*\(",body):
        return None
    if len(params)>1 and set(params)==set(keys) and not re.search(r"\bdata\b",body):
        lines[i]="function solve(data) {"
        return "named_parameters",lines,i+1,"    const { "+", ".join(params)+" } = data;"
    if len(params)==len(keys)==1:
        arg,key=map(re.escape,(params[0],keys[0]))
        if (re.search(r"\b"+arg+r"\s*(?:\?\.|\.)\s*"+key+r"\b",body)
                or re.search(r"\b"+arg+r"\s*\[\s*['\u0022]"+key+r"['\u0022]\s*\]",body)
                or re.search(r"\{[^{}]*\b"+key+r"\b[^{}]*\}\s*=\s*"+arg+r"\b",body)):
            return None
        return "single_field",lines,i+1,f"    {params[0]} = {params[0]}.{keys[0]};"
    return None


def adapt(language, keys, source):
    """Return a rule name and a program. The interface contains no expected answers or test verdicts."""
    if not keys or len(set(keys))!=len(keys) or not all(IDENTIFIER.fullmatch(k) for k in keys):
        return "unchanged",source
    if language=="python":
        edit=python_binding(source,keys)
    elif language=="javascript":
        edit=javascript_binding(source,keys)
    else:
        edit=None
    if edit is None:
        return "unchanged",source
    rule,lines,index,statement=edit
    lines.insert(index,statement)
    return rule,"\n".join(lines)+("\n" if source.endswith("\n") else "")
