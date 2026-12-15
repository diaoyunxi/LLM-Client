"""
TOOL_NAME: calculator
TOOL_DESCRIPTION: 执行基础数学运算，支持加减乘除、幂运算和取模
TOOL_PARAMETERS:
    expression:
        type: string
        description: 数学表达式，如 "1 + 2 * 3" 或 "10 / 2"
        required: true
"""

import math
import operator
import ast


def run(expression: str):
    """
    安全地计算数学表达式
    仅允许基本运算节点
    """
    try:
        # 使用 ast 解析并评估表达式，限制为安全操作
        node = ast.parse(expression, mode='eval')

        def _eval(node):
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            elif isinstance(node, ast.Constant):
                value = node.value
                # 只接受数值常量。放行字符串/bytes 时，'a' * 10**9 会绕过
                # 下面乘法只对 int 结果做的大小检查，直接分配上 GB 内存。
                if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
                    raise ValueError("只允许数值常量")
                return value
            elif isinstance(node, ast.Num):  # Python < 3.8
                return node.n
            elif isinstance(node, ast.BinOp):
                left = _eval(node.left)
                right = _eval(node.right)
                # 白名单是"数学运算"，非数值操作数（字符串拼接/重复等）
                # 不属于计算器语义，且会让上面的资源上限失效
                if any(isinstance(v, bool) or not isinstance(v, (int, float, complex))
                       for v in (left, right)):
                    raise ValueError("运算对象必须是数值")
                if isinstance(node.op, ast.Add):
                    return left + right
                elif isinstance(node.op, ast.Sub):
                    return left - right
                elif isinstance(node.op, ast.Mult):
                    result = left * right
                    # 防止超大数乘法消耗过多内存
                    if isinstance(result, int) and abs(result) > 10**1000:
                        raise ValueError("乘法结果超出安全范围")
                    return result
                elif isinstance(node.op, ast.Div):
                    return left / right
                elif isinstance(node.op, ast.Pow):
                    # 幂运算安全限制：指数绝对值不超过 1000，结果不超过 10^100
                    if isinstance(right, (int, float)) and abs(right) > 1000:
                        raise ValueError(f"指数过大 ({right})，安全限制 ±1000")
                    result = left ** right
                    if isinstance(result, (int, float)) and abs(result) > 1e100:
                        raise ValueError("计算结果超出安全范围 (±10^100)")
                    return result
                elif isinstance(node.op, ast.Mod):
                    return left % right
                elif isinstance(node.op, ast.FloorDiv):
                    return left // right
                else:
                    raise ValueError(f"不支持的操作: {type(node.op).__name__}")
            elif isinstance(node, ast.UnaryOp):
                operand = _eval(node.operand)
                if isinstance(node.op, ast.USub):
                    return -operand
                elif isinstance(node.op, ast.UAdd):
                    return +operand
                else:
                    raise ValueError(f"不支持的一元操作: {type(node.op).__name__}")
            elif isinstance(node, ast.Call):
                # 允许调用部分安全函数
                func_name = ""
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                allowed_funcs = {
                    'abs': abs,
                    'round': round,
                    'max': max,
                    'min': min,
                    'sum': sum,
                    'pow': pow,
                    'sqrt': math.sqrt,
                    'sin': math.sin,
                    'cos': math.cos,
                    'tan': math.tan,
                    'log': math.log,
                    'log10': math.log10,
                    'exp': math.exp,
                    'ceil': math.ceil,
                    'floor': math.floor,
                    # 注意: pi 和 e 是常量（ast.Name 节点），不应放在 allowed_funcs 中
                    # 否则用户写 pi() 或 e() 会触发 TypeError（float 不可调用）
                    # 它们已在下方 allowed_names 中正确处理
                }
                if func_name not in allowed_funcs:
                    raise ValueError(f"不允许调用的函数: {func_name}")
                args = [_eval(arg) for arg in node.args]
                return allowed_funcs[func_name](*args)
            elif isinstance(node, ast.Name):
                allowed_names = {
                    # 注意: pi 和 e 是常量（ast.Name 节点），不应放在 allowed_funcs 中
                    # 否则用户写 pi() 或 e() 会触发 TypeError（float 不可调用）
                    'pi': math.pi,
                    'e': math.e,
                    'inf': math.inf,
                    'nan': math.nan,
                }
                if node.id not in allowed_names:
                    raise ValueError(f"不允许使用的名称: {node.id}")
                return allowed_names[node.id]
            else:
                raise ValueError(f"不支持的节点类型: {type(node).__name__}")

        result = _eval(node)
        return {
            "expression": expression,
            "result": result,
            "type": type(result).__name__,
        }
    except ZeroDivisionError:
        return {"error": "除零错误"}
    except Exception as e:
        return {"error": f"计算错误: {type(e).__name__}"}
