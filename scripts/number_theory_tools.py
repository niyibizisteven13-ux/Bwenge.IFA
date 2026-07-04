import math
import random


def sieve_of_eratosthenes(n):
    if n < 2:
        return []
    sieve = [True] * (n + 1)
    sieve[0] = sieve[1] = False
    for candidate in range(2, int(math.sqrt(n)) + 1):
        if sieve[candidate]:
            for multiple in range(candidate * candidate, n + 1, candidate):
                sieve[multiple] = False
    return [i for i, is_prime_value in enumerate(sieve) if is_prime_value]


def is_prime(n, rounds=8):
    if n < 2:
        return False
    small_primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    if n in small_primes:
        return True
    if any(n % p == 0 for p in small_primes):
        return False

    d = n - 1
    s = 0
    while d % 2 == 0:
        s += 1
        d //= 2

    for _ in range(rounds):
        a = random.randrange(2, n - 2)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def prime_factors(n):
    if n == 0:
        raise ValueError("0 has infinitely many divisors and no finite prime factorization.")
    factors = []
    if n < 0:
        factors.append(-1)
        n = abs(n)

    divisor = 2
    while divisor * divisor <= n:
        while n % divisor == 0:
            factors.append(divisor)
            n //= divisor
        divisor += 1 if divisor == 2 else 2
    if n > 1:
        factors.append(n)
    return factors


def gcd_extended(a, b):
    old_r, r = abs(a), abs(b)
    old_s, s = 1, 0
    old_t, t = 0, 1

    while r:
        quotient = old_r // r
        old_r, r = r, old_r - quotient * r
        old_s, s = s, old_s - quotient * s
        old_t, t = t, old_t - quotient * t

    x = old_s if a >= 0 else -old_s
    y = old_t if b >= 0 else -old_t
    return old_r, x, y


def _mod_inverse(a, m):
    gcd, x, _ = gcd_extended(a, m)
    if gcd != 1:
        raise ValueError("Modular inverse does not exist.")
    return x % m


def rsa_demo():
    primes = sieve_of_eratosthenes(999)
    p = random.choice([prime for prime in primes if prime > 100])
    q = random.choice([prime for prime in primes if prime > 100 and prime != p])
    n = p * q
    phi = (p - 1) * (q - 1)

    e = 65537
    if math.gcd(e, phi) != 1:
        e = 17
    if math.gcd(e, phi) != 1:
        e = 3

    d = _mod_inverse(e, phi)
    message = min(42, n - 1)
    cipher = pow(message, e, n)
    decrypted = pow(cipher, d, n)

    print("RSA demo")
    print("=" * 40)
    print(f"Choose primes p={p}, q={q}")
    print(f"Compute n = p x q = {p} x {q} = {n}")
    print(f"Compute phi(n) = (p-1)(q-1) = {p - 1} x {q - 1} = {phi}")
    print(f"Choose public exponent e={e}, with gcd(e, phi) = {math.gcd(e, phi)}")
    print(f"Find d such that e x d == 1 mod phi: d={d}")
    print(f"Public key: (e={e}, n={n})")
    print(f"Private key: (d={d}, n={n})")
    print(f"Message: {message}")
    print(f"Encrypt: cipher = message^e mod n = {cipher}")
    print(f"Decrypt: message = cipher^d mod n = {decrypted}")
    return {
        "p": p,
        "q": q,
        "n": n,
        "phi": phi,
        "e": e,
        "d": d,
        "message": message,
        "cipher": cipher,
        "decrypted": decrypted,
    }


if __name__ == "__main__":
    print("Primes up to 50:", sieve_of_eratosthenes(50))
    print("Is 97 prime?", is_prime(97))
    print("Prime factors of 360:", prime_factors(360))
    print("gcd_extended(240, 46):", gcd_extended(240, 46))
    print()
    rsa_demo()
