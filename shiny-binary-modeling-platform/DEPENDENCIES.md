# Dependency Record

This document summarizes the package-level dependencies identified from the current main application source file.

## Core web application framework

- shiny
- shinydashboard
- shinycssloaders
- DT
- shinyjqui

## Data import and wrangling

- dplyr
- tidyr
- readxl
- readr
- vroom
- janitor
- glue
- zip

## Modeling and evaluation

- tidymodels
- recipes
- rsample
- yardstick
- randomForestSRC
- glmnet
- plsRglm
- gbm
- mboost
- e1071
- MASS
- xgboost
- caret
- broom
- pROC
- nricens

## Explainability and interpretation

- kernelshap
- shapviz
- DALEX
- DALEXtra

## Visualization and reporting

- ggplot2
- patchwork
- ComplexHeatmap
- RColorBrewer
- rmarkdown
- gt
- scales
- forcats
- htmltools

## Base and utility namespaces used explicitly

- stats
- tools

## Notes

- This list is derived from the current application source and explicit namespace calls.
- The software is presently organized as a monolithic Shiny application file (`app.R`).
- A locked environment file such as `renv.lock` is recommended for a later public release.
