# Security Policy

## Reporting a Vulnerability

Please report security issues privately to [founder@lishudijun.com](mailto:founder@lishudijun.com) rather than opening a public GitHub issue.

## Scope Note on Keyed-Projection Obfuscation (`WarpVecVaultKey`)

`WarpVecVaultKey` parameterizes a deterministic orthogonal transform $R(K)$ satisfying $\langle R(K) x_i, R(K) x_j \rangle = \langle x_i, x_j \rangle$. This prevents unauthorized plaintext queries without the key (wrong-key recall collapses to ~0%), **but because pairwise inner products between stored vectors are preserved, it is keyed projection obfuscation / tenant separation — NOT IND-CPA cryptographic encryption**. For threat models requiring protection against k-NN graph or known-plaintext correlation attacks on stolen cloud indexes, combine WarpVec with transport/storage encryption and access control.
