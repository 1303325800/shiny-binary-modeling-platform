# Optional Web Demo Deployment Notes

This note is provided only as a preparation aid. The current repository has not been deployed from this environment.

## Minimal path to a hosted demo

1. Create an account on `shinyapps.io`.
2. Install deployment tooling in R:

```r
install.packages("rsconnect")
```

3. Set account credentials in R using the token and secret from your shinyapps.io dashboard.
4. From the repository root, deploy:

```r
rsconnect::deployApp(appDir = ".", appPrimaryDoc = "app.R")
```

## Review-period caution

If the manuscript states that code is available only for peer review at this stage, do not publish a public unrestricted demo before confirming the intended release policy.

## Safer alternative

If a public demo is not yet appropriate, provide:

- the frozen source archive,
- reviewer-only code access,
- and static screenshots in the manuscript or supplementary material.
