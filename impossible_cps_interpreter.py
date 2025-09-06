import matplotlib.pyplot as plt
import networkx as nx

class Var:
    def __init__(self, name): self.n = name
    def __repr__(self): return self.n
class Lam:
    def __init__(self, p, b): self.p, self.b = p, b
    def __repr__(self): return f"(λ{self.p}.{self.b})"
class App:
    def __init__(self, f, a): self.f, self.a = f, a
    def __repr__(self): return f"({self.f} {self.a})"
class CallCC:
    def __init__(self, b): self.b = b
    def __repr__(self): return f"(call/cc {self.b})"
class Lit:
    def __init__(self, value): self.value = value
    def __repr__(self): return str(self.value)

def env_extend(env, k, v):
    return lambda x: v if x == k else env(x)
def env_lookup(env, k):
    return env(k)
def empty_env(x): raise Exception(f"Unbound var: {x}")

EVAL_TRACE = []
G = nx.DiGraph()
NODE_TYPE = {}

def eval_cps(expr, env, k, callcc=None, label=None):
    lid = label or f"eval:{repr(expr)}"
    EVAL_TRACE.append((lid, repr(expr)))
    if isinstance(expr, Var):
        res = env_lookup(env, expr.n)
        G.add_edge(lid, f"var:{expr.n}", label='Var')
        NODE_TYPE[f"var:{expr.n}"] = 'var'
        return k(res)
    elif isinstance(expr, Lam):
        fn = ("closure", expr.p, expr.b, env)
        G.add_edge(lid, f"lam:{repr(expr)}", label='Lam')
        NODE_TYPE[f"lam:{repr(expr)}"] = 'lam'
        return k(fn)
    elif isinstance(expr, App):
        def f_k(vf):
            def a_k(va):
                def apply_cps(cont):
                    if isinstance(vf, tuple) and vf[0]=="closure":
                        (tag, xp, xb, xenv) = vf
                        newenv = env_extend(xenv, xp, va)
                        G.add_edge(lid, f"beta:{repr(xb)}", label='Beta')
                        NODE_TYPE[f"beta:{repr(xb)}"] = 'beta'
                        return eval_cps(xb, newenv, cont, callcc, label="beta:"+repr(xb))
                    elif callable(vf):
                        return vf(va, cont)
                    else:
                        raise Exception(f"Not a function: {vf}")
                return apply_cps(k)
            return eval_cps(expr.a, env, a_k, callcc, label="arg:"+repr(expr.a))
        return eval_cps(expr.f, env, f_k, callcc, label="fn:"+repr(expr.f))
    elif isinstance(expr, CallCC):
        def callcc_k(f):
            if isinstance(f, tuple) and f[0] == "closure":
                (tag, xp, xb, xenv) = f
                def escape_fn(v, _):
                    return k(v)
                newenv = env_extend(xenv, xp, escape_fn)
                G.add_edge(lid, f"callcc_body:{repr(xb)}", label='CallCC')
                NODE_TYPE[f"callcc_body:{repr(xb)}"] = 'callcc'
                return eval_cps(xb, newenv, k, callcc, label="callcc_body:"+repr(xb))
            elif callable(f):
                return f(lambda v, _: k(v), k)
            else:
                raise Exception(f"call/cc applied to non-function {f}")
        return eval_cps(expr.b, env, callcc_k, callcc, label="call/cc")
    elif isinstance(expr, Lit):
        G.add_edge(lid, f"lit:{repr(expr.value)}", label='Lit')
        NODE_TYPE[f"lit:{repr(expr.value)}"] = 'lit'
        return k(expr.value)
    else:
        return k(expr)

def visualize_evaluation():
    colors = {'var':'#c6e2ff', 'lam':'#fffacd', 'beta':'#c1ffc1',
              'callcc':'#fbb4ae', 'lit':'#f8ccb1'}
    default_color = '#e0e0e0'
    node_types = [NODE_TYPE.get(n, '') for n in G.nodes]
    node_colors = [colors.get(nt, default_color) for nt in node_types]
    labels = nx.get_edge_attributes(G, 'label')
    plt.figure(figsize=(14,8))
    pos = nx.spring_layout(G, seed=43)
    nx.draw(G, pos, with_labels=True, font_size=9, node_color=node_colors,
            edge_color='gray', node_size=2000)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, font_size=8)
    plt.title("Lambda Calculus CPS: Evaluation/Call Graph (colored by node type)")
    plt.tight_layout()
    plt.show()

omega = Lam("x", App(Var("x"), Var("x")))
id_y = App(Lam("x", Var("x")), Var("y"))
church2 = Lam("f", Lam("x", App(Var("f"), App(Var("f"), Var("x")))))
simple_cc = App(Lam("k", App(Var("k"), Lit(5))), Lam("x", Var("x")))
withcc = CallCC(Lam("k", App(Lam("x", Var("x")), App(Var("k"), Lit(9)))))

def run_expr(expr, inputs=None):
    env = empty_env
    if inputs:
        for k, v in inputs.items():
            env = env_extend(env, k, v)
    result = []
    eval_cps(expr, env, lambda r: result.append(r))
    return result[0]

print("Eval: ω = Lam('x', App(Var('x'), Var('x'))) -- will not terminate")
try:
    # Uncomment to see non-termination: run_expr(App(omega, omega))
    print("omega skipped to prevent infinite loop.")
except Exception as e:
    print("Error:", e)
print()

print("Eval: (λx.x) y  == y")
print("Result:", run_expr(id_y, {"y":"Z"}), "\n")

print("Eval: Church numeral 2 applied to (lambda a: 'F(' + a + ')'), 'X'")
F = lambda arg, k: k("F(" + str(arg) + ")")
app2 = App(App(church2, Var("F")), Var("X"))
print("Result:", run_expr(app2, {"F": F, "X": "zero"}), "\n")

print("Eval: call/cc -- should produce 9 via early exit")
print("Result:", run_expr(withcc), "\n")

print("Eval Trace:", EVAL_TRACE)
visualize_evaluation()

print("-"*72)
print("This script is a tiny lambda calculus interpreter in pure CPS, supporting closures,\n"
      "applications, call/cc, custom environments, and full evaluation trace.\n"
      "Control and data never return in the usual way—they always 'continue' CPS-style,\n"
      "with the reduction/call graph visualized to trace the flow.\n"
      "You can extend this interpreter for more forms or more lambda calculus features.\n")
print("-"*72)
