a = float(input("First number: "))
op = input("Operator (+, -, *, /): ")
b = float(input("Second number: "))

ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else "Cannot divide by zero"}
print("Result:", ops.get(op, "Unknown operator"))
