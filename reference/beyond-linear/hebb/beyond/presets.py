"""Presets PROPOSED from the population pilot (site/data/beyond/population.json, `table`, T = 120, preference
start, 10 seeds); the numbers that justify them are in docs/findings_beyond.md. They were fixed from the
offline pilot alone, before circuit.py's learning gate was run. The page's owner decides; nothing else in
hebb/beyond depends on the choice except which settings circuit.py and support.py examine.

Crowded: N * 2 psi = 679 deg > 360. kappa = 0: 0/10 seeds evenly spaced, 3/10 fully covered (median
covered fraction 0.90), centres move < 1.6 deg from where they start. kappa = 0.3 (and 0.1, 1): 10/10 evenly
spaced (gap CV < 1e-6) and fully covered, centres move up to 81 deg. kappa = 1 also narrows the fields
(half-width 51.0 vs isolated 56.6 deg, 10/10). Unlike N = 12 at this alpha, every unit stays single-peaked
at kappa = 1, so both gate kappas have a well-defined geometry.

Sparse: N * 2 psi = 272 deg < 360. For every kappa in {0, 0.1, 0.3, 1}: 0/10 fully covered; at kappa = 0.3
median covered fraction 0.675 (range 0.63-0.73), half-width stays at the isolated discrete width (33 deg).
"""

CROWDED = dict(T=120, alpha=0.5, N=6, kappa=0.3, kappas_gate=(0.3, 1.0))

SPARSE = dict(T=120, alpha=0.8, N=4, kappa=0.3)

# Alternative crowded preset considered and not proposed (kappa = 1 gives multi-peaked, "horned" units in
# 10/10 seeds, so the predeclared geometry is undefined there; kappa = 0 already covers the ring in 8/10).
CROWDED_ALT = dict(T=120, alpha=0.5, N=12, kappa=0.3)
