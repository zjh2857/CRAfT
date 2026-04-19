from sympy import isprime

def main():
    N = 8192
    modulus = 2 * N
    target = 1000000000000

    remainder = target % modulus
    if remainder <= 1:
        start = target - remainder + 1
    else:
        start = target + (modulus - remainder) + 1

    offset = 0
    while True:
        current_down = start - offset
        # if current_down > 0 and isprime(current_down):
        #     print(len(bin(current_down))-2)
        #     print(current_down)
        #     break

        if offset != 0:
            current_up = start + offset
            if isprime(current_up):
                print(len(bin(current_down))-2)
                print(current_up)
                break

        offset += modulus

if __name__ == "__main__":
    main()