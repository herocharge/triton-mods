from antlr4 import *
from PtxVisitor import *
from PtxParser import *
from PtxLexer import *

import triton
import triton.language as tl
from triton.compiler import compile as triton_compile
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget


@triton.jit
def add_kernel(X, Y, Z, N):
    pid = tl.program_id(0)
    off = pid
    if off < N:
        tl.store(Z + off, tl.load(X + off) + tl.load(Y + off))
cc = 80  # target SM, e.g. A100

asts = (ASTSource(add_kernel, signature={
        "X": "*fp32",
        "Y": "*fp32",
        "Z": "*fp32",
        "N": "i32",
    }))

asm = (triton_compile(asts, target=GPUTarget("cuda", 80, 32), options={"ptx_version":80}))
# print(asm, type(asm))
# print(asm.asm["ptx"])
# force compilation
# kernel[(1,)](x, y, z, 1024)

# print(kernel.get_ptx())


# def value(dict_):
#     assert len(dict_)==1, 'dict has more than one value' # we're assuming a single env & a single input set
#     return list(dict_.values())[0]


source = asm.asm["ptx"]

# 1. Input
input_stream = InputStream(source)

# 2. Lexer
lexer = PtxLexer(input_stream)

# 3. Token stream
tokens = CommonTokenStream(lexer)
# 4. Parser
parser = PtxParser(tokens)

# 5. Entry rule
tree = parser.prog()   # must match grammar entry rule



# class MyVisitor(PtxVisitor):

#     def visit(self, tree):
#         if "reg" in type(tree).__name__:
#             print("Dispatching:", type(tree).__name__, tree.toStringTree(recog=parser))
#         for i in range(tree.getChildCount()):
#             c = tree.getChild(i)
#             self.visit(c)
#         # return super().visitChildren(tree)

# # 6. Visitor
# visitor = MyVisitor()
# result = visitor.visit(tree)

# print(result)

class DebugVisitor(PtxVisitor):

    def visitIdentifier_decl(self, ctx):
        print("ADD node tokens:")
        self.print_tokens(ctx)
        return super().visitIdentifier_decl(ctx)

    def print_tokens(self, ctx):
        start = ctx.start.tokenIndex
        stop = ctx.stop.tokenIndex
        for i in range(start, stop + 1):
            t = self.tokens.tokens[i]
            print((t.text), end="")
        print()

visitor = DebugVisitor()
visitor.tokens = tokens   # attach token stream
visitor.visit(tree)






