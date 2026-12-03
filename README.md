# Constant powered-distance sums on a circle: regular polygons with at most eighteen vertices

Yitzchak Shmalo, December 2026. Zenodo: https://doi.org/10.5281/zenodo.24787840

Nikolov and Rafailov conjectured (Bosuwan later allowed a shift H >= 0) that if n distinct points x_j in the plane
make sum_j (H + |y - x_j|^2)^(n-1) constant on the circle |y| = R, then they are the vertices of a regular n-gon
centred at the origin. The paper proves this for every n <= 18, and for every n when all points lie in the closed
disc of radius sqrt(R^2 + H). It also gives a stability estimate and shows that the positivity test behind both
proofs fails for every n >= 19.

Files:

- `paper/main.tex`, `paper/main.pdf`: the paper.
- `certify_circles.py`, `verify_circles.py`: two separate programs that prove the three-variable inequality of
  Theorem 6.1 for n = 2, ..., 18 in exact integer and rational arithmetic. Standard library only.
  Outputs: `circle_certificates.txt`, `circle_crosscheck.txt`.
- `check_reduction.py`: exact checks of the identities of Section 5, of the explicit failure at n = 19 and of the
  derivative in Section 9. Standard library only. Output: `reduction_checks.txt`.
- `check_stability.py` (numpy) and `check_pairing.py` (mpmath): floating-point checks of Proposition 4.5, of the
  margin in Theorem 6.1 on a grid, and of Theorem 1.3. They are not part of any proof.
  Outputs: `sanity_checks.txt`, `pairing_checks.txt`.
- `SHA256SUMS`: checksums of the files above.

To run: `python certify_circles.py`, and likewise for the other scripts, with Python 3.10 or later. The two
certificate programs run n = 2, ..., 18 by default and accept particular values of n as arguments;
`python certify_circles.py 19` and `python verify_circles.py 19` stop with an assertion error, since the
inequality is false for n = 19.
