from itertools import permutations
from math import comb, factorial, gcd, lcm
from pathlib import Path
from tempfile import NamedTemporaryFile

import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy.polys.rings import ring


def determinant(matrix, one):
    size = len(matrix)
    total = one * 0
    for order in permutations(range(size)):
        inversions = sum(order[i] > order[j] for i in range(size) for j in range(i+1, size))
        term = one * (-1)**inversions
        for row, col in enumerate(order):
            term *= matrix[row][col]
        total += term
    return total


def first_cofactors(matrix, one):
    return [(-1)**j * determinant([row[1:] for i, row in enumerate(matrix) if i != j], one)
            for j in range(len(matrix))]


def field_columns(n, x2, y2, spin):
    one = spin.ring.one
    scale = lcm(*range(1, 2*n))
    moments = [(scale // (j+1)) * (spin*(x2-1)**(j+1) + (1-spin)*(y2-1)**(j+1))
               for j in range(2*n-1)]
    matrix = [moments[i:i+n] for i in range(n)]
    cofactors = first_cofactors(matrix, one)

    def column(z2):
        result = one * 0
        for j, cofactor in enumerate(cofactors):
            integral = sum((-1)**(j-k)*comb(j,k)*(scale // (2*k+1))*z2**k
                           for k in range(j+1))
            result += cofactor * integral
        return result

    return column(one), column(x2), column(y2), scale**n


def ernst_terms(n):
    polynomials, a, b, s = ring("A,B,s", sp.ZZ)
    x2, y2 = 1+a, 1+b
    f, u, v, scale = field_columns(n, x2, y2, s)
    fx, fy = 2*f.diff(a), 2*f.diff(b)
    ux, uy = u+2*x2*u.diff(a), 2*u.diff(b)
    vx, vy = 2*v.diff(a), v+2*y2*v.diff(b)
    df = a*fx+2*x2*(a*fx).diff(a) - b*fy-2*y2*(b*fy).diff(b)
    du = 2*(a*ux).diff(a) - b*uy-2*y2*(b*uy).diff(b)
    dv = a*vx+2*x2*(a*vx).diff(a) - 2*(b*vy).diff(b)
    ff = a*x2*fx**2 - b*y2*fy**2
    uf = a*ux*fx - b*y2*uy*fy
    vf = a*x2*vx*fx - b*vy*fy
    gg_real = s*(a*ux**2-b*x2*y2*uy**2) - (1-s)*(a*x2*y2*vx**2-b*vy**2)
    gg_mixed = a*ux*vx - b*uy*vy
    gg_u = u*gg_real + 2*(1-s)*y2*v*gg_mixed
    gg_v = 2*s*x2*u*gg_mixed - v*gg_real
    norm = s*x2*u**2 + (1-s)*y2*v**2
    f2 = f**2
    gap = norm - f2
    factors = (gap*f2, -gap*f*df, -2*gap*f, 2*gap*ff, -2*f2, 4*f*norm, -2*norm*ff)
    for label, z, dz, zf, gg in (("Re / (p x)", u, du, uf, gg_u),
                                  ("Im / (-q y)", v, dv, vf, gg_v)):
        terms = [factor*value for factor, value in zip(factors, (dz,z,zf,z,gg,zf,z))]
        yield label, scale, terms


def algebraic_sum(values):
    result = ""
    for value in values:
        if result:
            result += " - " if value < 0 else " + "
        elif value < 0:
            result = "-"
        result += str(abs(value))
    return result or "0"


def monomial(names, powers):
    factors = []
    for symbol, power in zip(names, powers):
        if power:
            factors.append(symbol if power == 1 else f"{symbol}^{power}")
    return " ".join(factors) or "1"


def check_columns(out, label, columns):
    keys = sorted(set().union(*columns), reverse=True)
    if not keys:
        raise ArithmeticError(f"Empty comparison: {label}")
    out.write(f"\n{label}   ({len(keys)} monomials)\n")
    names = [str(symbol) for symbol in columns[0].ring.symbols]
    for key in keys:
        values = [int(column.get(key, 0)) for column in columns]
        divisor = gcd(*values)
        if not divisor or sum(values):
            raise ArithmeticError(f"{label}, {key}: {values}")
        reduced = [x // divisor for x in values]
        out.write(f"{monomial(names, key)}   g={divisor}    0 = {algebraic_sum(reduced)}\n")
    return len(keys)


def report_ernst(out):
    out.write("\nEq. (C.19)   Full complex Ernst equation\n")
    out.write("A=x^2-1, B=y^2-1, s=p^2, q^2=1-s. F and G below include the indicated common scale.\n")
    out.write("F=Q_1(1), G=p x U - i q y V, N=G conjugate(G), J=N-F^2.\n")
    out.write("D is the divergence operator of (30). The seven signed columns, in order, are\n")
    out.write("J F^2 D G, -J F G D F, -2 J F Gamma(G,F), 2 J G Gamma(F,F),\n")
    out.write("-2 conjugate(G) F^2 Gamma(G,G), 4 F N Gamma(G,F), -2 N G Gamma(F,F).\n")
    out.write("The real and imaginary parts have polynomial factors p x and -q y, respectively.\n")
    count = 0
    for n in (2,3,4):
        for part, scale, columns in ernst_terms(n):
            label = f"n={n}   {part}   F,G scale={scale}   equation scale={scale}^5"
            count += check_columns(out, label, columns)
    return count


def moment_block(n, e, lam):
    scale = lcm(*range(1, 2*n))
    moments = [(scale//(k+1))*(e**(k+1)-(-1)**k*lam) for k in range(2*n-1)]
    matrix = [moments[i:i+n] for i in range(n)]
    return matrix, scale


def scalar_data(n):
    polys, e, lam = ring("eta,lambda", sp.ZZ)
    matrix, scale = moment_block(n, e, lam)
    v = first_cofactors(matrix, polys.one)
    B = determinant(matrix, polys.one)
    A = (1+lam)*e*scale*v[0]
    A1 = A.diff(e)*B - A*B.diff(e)
    A2 = A1.diff(e)*B - 2*A1*B.diff(e)
    return e, A, B, A1, A2


def report_dale(out):
    out.write("\nEq. (27)   Cosgrove-Dale equation\n")
    out.write("L=lcm(1,...,2n-1), B=det(L M), v is the first row of the adjugate of L M.\n")
    out.write("A=(1+lambda) eta L v_0, H=A/B, A1=A' B-A B', A2=A1' B-2 A1 B'.\n")
    out.write("H'=A1/B^2, H''=A2/B^3. Each row is from the equation multiplied by B^6.\n")
    out.write("The first three columns expand eta^2 (1+eta)^2 A2^2. The next six expand\n")
    out.write("-4 A1 (eta A1 - A B) (-n^2 B^2 + A B - (1+eta) A1), in product order.\n")
    count = 0
    for n in (2,3,4):
        e, A, B, A1, A2 = scalar_data(n)
        out.write(f"\nn={n}, L={lcm(*range(1,2*n))}\nA = {A}\nB = {B}\n")
        square = A2**2
        columns = [e**2*square, 2*e**3*square, e**4*square]
        for first in (e*A1, -A*B):
            for second in (-n*n*B**2, A*B, -(1+e)*A1):
                columns.append(-4*A1*first*second)
        count += check_columns(out, f"n={n}   Eq. (27)", columns)
    return count


def critical_slope(n, polys):
    eta, a = sp.symbols("eta a", real=True)
    z = sp.Symbol("z")
    ell, coeffs = interpolation_pair(n, eta, a)
    left = sum(c*z**j for j, c in enumerate(ell))
    right = sum(c*z**j for j, c in enumerate(coeffs))
    wr = (1-eta*z**2)*(right*left.diff(z)-left*right.diff(z))+eta*z*left*right
    quotient, rest = sp.div(wr, (1+z**2)**(n-1), z)
    if rest != 0 or sp.degree(quotient, z) != 1:
        raise ArithmeticError("Expected a single critical direction")
    quotient = sp.Poly(quotient, z)
    ratio = sp.cancel(quotient.nth(0)/(a*quotient.nth(1)))

    def lift(expr):
        coeff = sp.Poly(expr, eta, a, domain=sp.ZZ).as_dict()
        if any(j % 2 for i, j in coeff):
            raise ArithmeticError("Sign dependence after removing i q/p")
        return polys.from_dict({(i, j//2): int(c) for (i, j), c in coeff.items()})

    num, den = map(lift, sp.fraction(ratio))
    if den.LC < 0:
        num, den = -num, -den
    return polys.to_field().new(num, den)


def slope_derivatives(w):
    eta, lam = w.field.gens
    w1 = w.diff(eta)
    w2 = w1.diff(eta)
    r = -lam*w**2
    r1 = -2*lam*w*w1
    r2 = -2*lam*(w1**2+w*w2)
    return r, r1, r2


def metric_reference(n, polys):
    variable, lam = polys.gens
    matrix, _ = moment_block(n, variable, lam)
    field = polys.to_field()
    eta, _ = field.gens
    tau = field.new(determinant(matrix, polys.one), polys.one)
    H = eta*(1+eta)*tau.diff(eta)/tau - n*n*eta
    H1 = H.diff(eta)
    return tau, H, H1, H1.diff(eta)


def recover_metric(n, eta, r, b):
    base = n*n/(1-r)
    bend = (eta*(1+eta)*b)**2/(4*r*(1-r))
    return base, -bend, -r*base, r*bend


def check_rational(out, label, terms):
    denom = terms[0].denom
    for term in terms[1:]:
        denom = denom.lcm(term.denom)
    if denom.LC < 0:
        denom = -denom
    columns = [t.numer*denom.exquo(t.denom) for t in terms]
    return check_columns(out, label, columns)


def merger_roots(out, tau, w, r):
    eta, _ = r.field.gens
    lam = sp.Symbol("lambda")

    def at_one(poly):
        coeffs = {}
        for (i, j), c in poly.items():
            coeffs[j] = coeffs.get(j, 0)+int(c)
        return sp.Poly.from_dict({(j,): c for j, c in coeffs.items()}, lam, domain=sp.ZZ)

    candidates = at_one((1+eta*r).numer).sqf_part()
    excluded = at_one(tau.numer)*at_one(w.denom)*at_one(r.denom)
    singular = candidates.gcd(excluded)
    allowed = candidates.exquo(singular).primitive()[1]
    if allowed.LC() < 0:
        allowed = -allowed
    roots = allowed.real_roots()
    roots = [sp.simplify(root) for root in roots if root.is_positive]
    if len(roots) != allowed.count_roots(0, sp.oo):
        raise ArithmeticError("Unresolved positive merger root")
    out.write(f"\neta=1, excluded factor = {written(sp.factor(singular.as_expr()))}\n")
    out.write(f"eta=1, regular factor = {written(sp.factor(allowed.as_expr()))}\n")
    out.write(f"Positive regular roots = {len(roots)}\n")
    return roots


def at_point(f, level, param):
    def evaluate(poly):
        result = 0
        for (i, j), c in poly.items():
            result += int(c)*level**i*param**j
        return sp.expand(result)

    denominator = evaluate(f.denom)
    if denominator == 0:
        raise ArithmeticError("Zero denominator in Eq. (50)")
    return sp.simplify(evaluate(f.numer)/denominator)


def inverse_example(out, n, slopes, reference, level, param):
    r, r1, r2 = [at_point(f, level, param) for f in slopes]
    if r.is_negative is not True:
        raise ArithmeticError("Expected a rotating level")
    angular = sp.simplify(1+level*r)
    if angular == 0:
        if r1 != 0:
            raise ArithmeticError("Nonzero first derivative at a merger")
        b = sp.simplify(r2/r)
        branch = "merger, b=r''/r"
    else:
        b = sp.simplify(r1/angular)
        branch = "ordinary, b=r'/(1+eta r)"
    p0, p1, m0, m1 = recover_metric(n, level, r, b)
    plus, minus = sp.simplify(p0+p1), sp.simplify(m0+m1)
    tau, H, H1, H2 = [at_point(f, level, param) for f in reference]
    if tau == 0 or (H == 0) != (angular == 0):
        raise ArithmeticError("Incorrect level for Eq. (50)")
    expected = sp.simplify(H-level*H1)
    out.write(f"\nn={n}, eta={level}, lambda={param}   {branch}\n")
    out.write(f"H={H}, H'={H1}, H''={H2}, r={r}, r'={r1}, r''={r2}\n")
    for label, lhs, rhs in (("b", b, sp.simplify(H2/expected)), ("D+", plus, expected), ("D-", minus, -H1)):
        if sp.simplify(lhs-rhs) != 0:
            raise ArithmeticError(f"Eq. (50) failed for {label}")
        out.write(f"{label}    0 = ({lhs}) - ({rhs})\n")
    return angular == 0


def report_inverse(out):
    out.write("\nEq. (50)   Direct inversion of the critical slope\n")
    out.write("With a=q/p and z=i t, use the interpolation polynomials l(z) and h(z).\n")
    out.write("Divide (1-eta z^2)(h l_z-l h_z)+eta z l h by (1+z^2)^(n-1).\n")
    out.write("For the remaining c0+c1 z, t*=i a w with w=c0/(a c1), lambda=a^2.\n")
    out.write("Differentiate at fixed lambda before inserting any parameter values.\n")
    out.write("r=-lambda w^2, r'=-2 lambda w w', r''=-2 lambda ((w')^2+w w'').\n")
    out.write("Use b=r'/(1+eta r) on ordinary levels and b=r''/r at a merger.\n")
    out.write("E=eta(1+eta), U=n^2/(1-r), V=(E b)^2/[4 r(1-r)].\n")
    out.write("Only the comparison uses H=E tau'/tau-n^2 eta, tau=det(L M) with L as in (27).\n")
    out.write("At eta=1 solve 1+eta r=0 and exclude tau=0 and poles of w or r.\n")
    out.write("D0=H-eta H', D1=-H', k=H''/D0. Each signed column has the same\n")
    out.write("positive-leading least common denominator cleared within its table.\n")
    count = 0
    ordinary = mergers = 0
    for n in (2,3,4):
        polys, _, _ = ring("eta,lambda", sp.ZZ)
        w = critical_slope(n, polys)
        eta, _ = w.field.gens
        slopes = slope_derivatives(w)
        r, r1, r2 = slopes
        angular = 1+eta*r
        b = r1/angular
        p0, p1, m0, m1 = recover_metric(n, eta, r, b)
        reference = metric_reference(n, polys)
        tau, H, H1, H2 = reference
        d0, d1 = H-eta*H1, -H1
        k = H2/d0
        out.write(f"\nn={n}\nw numerator = {written(w.numer)}\nw denominator = {written(w.denom)}\n")
        checks = (
            ("r D0 + D1", [r*d0, d1]),
            ("r' - k - eta r k", [r1, -k, -eta*r*k]),
            ("r'' - r k - (1+eta r) k' - eta (1+eta r) k^2",
             [r2, -r*k, -angular*k.diff(eta), -eta*angular*k**2]),
            ("D+: U - V - D0", [p0, p1, -d0]),
            ("D-: -r U + r V - D1", [m0, m1, -d1]))
        for label, terms in checks:
            count += check_rational(out, label, terms)
        if inverse_example(out, n, slopes, reference, sp.Integer(2), sp.Integer(4)):
            raise ArithmeticError("Expected an ordinary example")
        ordinary += 1
        for root in merger_roots(out, tau, w, r):
            if not inverse_example(out, n, slopes, reference, sp.Integer(1), root):
                raise ArithmeticError("Expected a merger")
            mergers += 1
    out.write(f"\nExact examples: {ordinary} ordinary, {mergers} mergers.\n")
    return count


def written(value):
    return str(value).replace("**", "^")


def report_cofactors(out):
    out.write("\nEq. (B.8)   Signed cofactors in column 0 of the Hankel matrix\n")
    b = sp.symbols("b0:7")
    _, b1, b2, b3, b4, b5, b6 = b
    printed = {
        2: (b2, -b1),
        3: (b2*b4-b3**2, b2*b3-b1*b4, b1*b3-b2**2),
        4: (b2*b4*b6-b2*b5**2-b3**2*b6+2*b3*b4*b5-b4**3,
            -b1*b4*b6+b1*b5**2+b2*b3*b6-b2*b4*b5-b3**2*b5+b3*b4**2,
            b1*b3*b6-b1*b4*b5-b2**2*b6+b2*b4**2+b2*b3*b5-b3**2*b4,
            -b1*b3*b5+b1*b4**2+b2**2*b5-2*b2*b3*b4+b3**3)
    }
    count = 0
    for n, reference in printed.items():
        matrix = [b[i:i+n] for i in range(n)]
        computed = first_cofactors(matrix, sp.Integer(1))
        out.write(f"\nn={n}\n")
        for j, (formula, reported) in enumerate(zip(computed, reference)):
            if sp.expand(formula-reported) != 0:
                raise ArithmeticError(f"C({n},{j}) disagrees with Eq. (B.8)")
            minor = [row[1:] for i, row in enumerate(matrix) if i != j]
            products = []
            for order in permutations(range(n-1)):
                parity = sum(order[i] > order[k] for i in range(n-1) for k in range(i+1,n-1))
                products.append((-1)**(j+parity)*sp.prod(minor[i][col] for i,col in enumerate(order)))
            if sp.expand(sum(products)-formula) != 0:
                raise ArithmeticError("Inconsistent minor expansion")
            expanded = " + ".join(written(term) for term in products).replace("+ -", "- ")
            out.write(f"C({n},{j}) = {written(formula)}\n")
            out.write(f"  0 = {expanded} - ({written(reported)})\n")
            count += 1
    return count


def interpolation_pair(n, eta, a):
    z = [sp.Integer(1)]
    for k in range(1, n):
        rhs = {1: 2, 2: 1}.get(k, 0) * eta / (1 + eta)
        cross = sum(z[h] * z[k-h] for h in range(1, k))
        z.append(sp.cancel((rhs - cross) / 2))

    rows = []
    for k in range(n):
        scale = (1 + eta)**k
        row = [sp.I**j * comb(j, k) * scale for j in range(n+1)]
        for j in range(n):
            product = sum(z[k-h] * comb(j, h) for h in range(k+1))
            row.append(-(1 - sp.I*a) * sp.I**j * sp.cancel(scale * product))
        entries = [value.expand().as_real_imag() for value in row]
        rows.extend(zip(*entries))

    matrix = DomainMatrix.from_Matrix(sp.Matrix(rows)).clear_denoms(convert=True)[1]
    basis = matrix.nullspace()
    if basis.shape[0] != 1:
        raise ArithmeticError("The interpolation kernel must be one-dimensional.")
    vector = list(basis.primitive()[1].to_Matrix())
    if eta.is_number and next(x for x in vector if x) < 0:
        vector = [-x for x in vector]
    return vector[:n+1], vector[n+1:]


def moment_cofactors(n, eta, a):
    moments = [(eta**(k+1) - a**2 * (-1)**k)/(k+1) for k in range(2*n-1)]
    matrix = sp.Matrix(n, n, lambda i, j: moments[i+j])
    v = [(-1)**j * matrix.minor_submatrix(0, j).det(method="domain-ge")
         for j in range(n)]
    tau = sp.expand(sum(moments[j] * v[j] for j in range(n)))
    if tau == 0:
        raise ValueError("det M = 0. Eq. (38) requires a regular conic.")
    if v[-1] == 0:
        raise ArithmeticError("The leading cofactor is zero.")
    return v, tau


def expand_identity(n, eta, a):
    eta, a = sp.sympify(eta), sp.sympify(a)
    if n < 1 or eta.is_positive is False or a == 0:
        raise ValueError("Use n >= 1, eta > 0 and q/p nonzero.")
    m = n - 1
    v, tau = moment_cofactors(n, eta, a)
    ell, r = interpolation_pair(n, eta, a)

    norm = sp.Rational(4**m * factorial(m)**2, factorial(2*m+1))
    value = sum(sp.I**j * coef for j, coef in enumerate(r))
    b2 = sp.expand(value * sp.conjugate(value)) / norm
    if b2 == 0:
        raise ArithmeticError("Invalid normalization at t=1.")

    rows = [[] for _ in range(2*n)]
    for i, ri in enumerate(r):
        for j, lj in enumerate(ell):
            if j != i:
                rows[i+j-1].append((j-i)*ri*lj)
            if j != i+1:
                rows[i+j+1].append(eta*(i+1-j)*ri*lj)

    even = (-1)**n * a * sum((-1)**j * x for j, x in enumerate(v))
    odd = eta * sum(eta**j * x for j, x in enumerate(v))
    denominator = (1+eta)**m * v[-1]
    for k, terms in enumerate(rows):
        endpoint = even if k % 2 == 0 else odd
        target = b2 * comb(m, k//2) * endpoint
        difference = sp.expand(denominator * sum(terms) - target)
        if difference != 0:
            raise ArithmeticError(f"Eq. (38) failed at n={n}, k={k}: {difference}")
        terms.append(-target / denominator)
        if not eta.is_number:
            rows[k] = [sp.expand(denominator*x) for x in terms[:-1]] + [-sp.expand(target)]
    return rows, ell, r, tau, v


def report_wronskian(out):
    out.write("\nEq. (38)   Wronskian coefficients from independent interpolation and moment systems\n")
    out.write("a=q/p, t=Y/X, m=n-1, b L(1,t)/p=sum l_j (i t)^j, b R(1,t)=sum r_j (i t)^j.\n")
    out.write("Each row for Y-degree k is scaled by b^2/(p i^(k+1)). The last column is minus the endpoint term.\n")
    out.write("The preceding columns come from (j-i) r_i l_j for i+j=k+1 and eta (i+1-j) r_i l_j for i+j=k-1.\n")
    out.write("In the symbolic tables we further multiply by (1+eta)^m v_m and the listed integer L.\n")
    out.write("Here v is the first adjugate row of the unscaled moment matrix M.\n")
    eta, a = sp.symbols("eta a", real=True)
    polys, _, _ = ring("eta,a", sp.ZZ)
    total = 0
    for n in (2,3,4):
        rows, _, _, _, _ = expand_identity(n, eta, a)
        for k, terms in enumerate(rows):
            pieces = [sp.Poly(x, eta, a, domain=sp.QQ).as_dict() for x in terms]
            scale = lcm(*(int(x.q) for piece in pieces for x in piece.values()))
            columns = [polys.from_dict({key:int(value*scale) for key,value in piece.items()})
                       for piece in pieces]
            name = monomial(("X","Y"),(2*n-1-k,k))
            check_columns(out, f"n={n}   {name}   L={scale}", columns)
            total += 1
    out.write("\nExact numerical coefficients for both signs of rotation\n")
    for n, ratio in ((2,1),(3,2),(4,1)):
        pair = []
        for value in (ratio,-ratio):
            rows, ell, r, tau, v = expand_identity(n, 1, value)
            pair.append(rows)
            H = (1+value**2)*v[0]/tau
            out.write(f"\nn={n}, eta=1, q/p={value}, det M={tau}, H={H}\n")
            out.write(f"l={tuple(ell)}, r={tuple(r)}\n")
            for k, terms in enumerate(rows):
                if sum(terms) != 0:
                    raise ArithmeticError(f"Incorrect sum at k={k}")
                name = monomial(("X","Y"),(2*n-1-k,k))
                out.write(f"{name:<10} 0 = {algebraic_sum(terms)}\n")
        for k, (forward, backward) in enumerate(zip(*pair)):
            if backward != [(-1)**(k+1)*term for term in forward]:
                raise ArithmeticError(f"Incorrect rotation sign at k={k}")
        out.write("Verified the factor (-1)^(k+1) under reversal of q for every term.\n")
    return total


def main():
    target = Path(__file__).resolve().with_name("1.txt")
    sections = (
        ("(B.8)", "signed Hankel cofactors", report_cofactors),
        ("(38)", "homogeneous Wronskian coefficients", report_wronskian),
        ("(27)", "Cosgrove-Dale monomial rows", report_dale),
        ("(50)", "direct slope inversion monomial rows", report_inverse),
        ("(C.19)", "real and imaginary Ernst monomial rows", report_ernst),
    )
    results = []
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                  dir=target.parent, prefix="1-", suffix=".tmp", delete=False)
    try:
        with temporary as out:
            out.write("Critical geometry of the Yamazaki-Hori solutions\n")
            out.write("Exact checks for orders 2, 3 and 4\n")
            out.write("For tables with g, multiply each signed entry by g to recover its full coefficient.\n")
            out.write("Here g is the positive greatest common divisor of all entries in that row.\n")
            out.write("Zero entries retain their column positions. A missing monomial has zero entries in every column.\n")
            for number, description, compute in sections:
                count = compute(out)
                line = f"Eq. {number}   {count} {description}"
                results.append(line)
                print(line, flush=True)
            out.write("\nSummary\n" + "\n".join(results) + "\nAll identities passed.\n")
        Path(temporary.name).replace(target)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    print("Wrote 1.txt", flush=True)


if __name__ == "__main__":
    main()
