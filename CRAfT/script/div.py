d = 123

temp_d = abs(d)
scale_factor = 1.0

while temp_d >= 1.0:
    temp_d /= 2.0
    scale_factor *= 2.0


while temp_d < 0.5 and temp_d > 0:
    temp_d *= 2.0
    scale_factor /= 2.0
    
scaled_d = temp_d

x = 3 - 2 * scaled_d

iterations = 4
for _ in range(iterations):
    x = x * (2 - scaled_d * x)

result = x / scale_factor

print(f"Input: {d}")
print(f"Approximated 1/d: {result}")
print(f"Actual 1/d: {1/d}")
print(f"Difference: {abs((1/d) - result)}")