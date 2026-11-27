# Selected-model interpretation

## Model

- Model: `XGB@RDKit+xTB+ACSF`
- Split: `seed=1`, `test_size=0.20`
- Train RMSE/R2: `0.0676` / `0.9947`
- Test RMSE/R2: `0.2121` / `0.9459`

## Sign prediction by split

- Train: `265/265` correct among nonzero targets (`100.0%`); true-zero rows excluded: `61`
- Test: `65/71` correct among nonzero targets (`91.5%`); true-zero rows excluded: `11`

## ee-ddG convention

The original ee is defined as `(R - S) / (R + S)`. The dataset uses:

```text
DDG = DeltaG_S^ddagger - DeltaG_R^ddagger
DDG = R * (TEMP + 273.15) * ln((1 + ee) / (1 - ee))
ee = tanh(DDG / (2RT))
```

Therefore, positive ee corresponds to positive DDG, and negative ee corresponds to negative DDG.

Formula check from `/home/iaw/DATA2/AAReact/DataSet/data/full_data_478.csv`:

- Valid rows: `478`
- Max absolute formula error: `4.951e-10`
- Mean absolute formula error: `1.468e-10`
- Opposite-sign non-zero ee/DDG rows: `0`

## SHAP interpretation rule

- Positive SHAP value raises DDG and pushes the prediction toward R-major / positive ee.
- Negative SHAP value lowers DDG and pushes the prediction toward S-major / negative ee.

## Contribution by descriptor source

- RDKit: 67.9%
- xTB: 13.1%
- ACSF: 11.1%
- Condition: 7.9%

## Contribution by molecular role / condition

- Catalyst features: 71.1%
- Reactant features: 17.7%
- Pressure: 7.4%
- Solvent features: 3.3%
- Temperature: 0.5%

## Top SHAP features

- 1. `CAT_SlogP_VSA6` (RDKit, mean |SHAP| = 0.1125)
- 2. `PRESSURE` (Condition, mean |SHAP| = 0.0996)
- 3. `REA_BCUT2D_MWHI` (RDKit, mean |SHAP| = 0.0908)
- 4. `CAT_VSA_EState6` (RDKit, mean |SHAP| = 0.0892)
- 5. `REA_MaxAbsEStateIndex` (RDKit, mean |SHAP| = 0.0855)
- 6. `CAT_ACSF8` (ACSF, mean |SHAP| = 0.0610)
- 7. `CAT_VSA_EState1` (RDKit, mean |SHAP| = 0.0540)
- 8. `CAT_VSA_EState8` (RDKit, mean |SHAP| = 0.0459)
- 9. `CAT_XTB17` (xTB, mean |SHAP| = 0.0445)
- 10. `CAT_MinEStateIndex` (RDKit, mean |SHAP| = 0.0318)
