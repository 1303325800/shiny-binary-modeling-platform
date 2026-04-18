# ==============================================================================
# I. Environment Setup: Load Required Libraries
# ==============================================================================
# Base Shiny Framework
library(shiny)
library(shinydashboard)
library(shinycssloaders)
library(DT)
library(shinyjqui)

# Data Processing & Visualization
library(dplyr)
library(ggplot2)
library(patchwork)
library(janitor)
library(readxl)
library(vroom)
library(readr)
library(zip)
library(glue)
library(tidyr)

# TidyModels Framework (Core)
library(tidymodels)
library(recipes)
library(rsample)
library(yardstick)

# XAI (Explainable AI) Engines
library(kernelshap)
library(shapviz)
library(DALEX)
library(DALEXtra)
library(pROC)

# Model Engines
library(openxlsx)
library(randomForestSRC)
library(glmnet)
library(plsRglm)
library(gbm)
library(mboost)
library(e1071)
library(MASS)
library(xgboost)
library(caret)
library(broom)

# Visualization & Reporting
library(ComplexHeatmap)
library(RColorBrewer)
library(rmarkdown)


# ==============================================================================
# II. Global Functions: Algorithm Engines
# ==============================================================================

# --- Master ML Dispatcher ---
RunML <- function(method, Train_set, Train_label, mode = "Model", classVar){
  method = gsub(" ", "", method)
  method_name = gsub("(\\w+)\\[(.+)\\]", "\\1", method)
  method_param = gsub("(\\w+)\\[(.+)\\]", "\\2", method)
  
  method_param = switch(
    EXPR = method_name,
    "Enet" = list("alpha" = as.numeric(gsub("alpha=", "", method_param))),
    "Stepglm" = list("direction" = method_param),
    NULL
  )
  
  args = list("Train_set" = Train_set,
              "Train_label" = Train_label,
              "mode" = mode,
              "classVar" = classVar)
  args = c(args, method_param)
  
  obj <- do.call(what = paste0("Run", method_name),
                 args = args)
  
  return(obj)
}

# --- Algorithms Implementation ---
RunEnet <- function(Train_set, Train_label, mode, classVar, alpha){
  cv.fit = cv.glmnet(x = as.matrix(Train_set),
                     y = Train_label[[classVar]],
                     family = "binomial", alpha = alpha, nfolds = 10)
  fit = glmnet(x = as.matrix(Train_set),
               y = Train_label[[classVar]],
               family = "binomial", alpha = alpha, lambda = cv.fit$lambda.min)
  fit$subFeature = colnames(Train_set)
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(ExtractVar(fit))
}

RunLasso <- function(Train_set, Train_label, mode, classVar){
  RunEnet(Train_set, Train_label, mode, classVar, alpha = 1)
}

RunRidge <- function(Train_set, Train_label, mode, classVar){
  RunEnet(Train_set, Train_label, mode, classVar, alpha = 0)
}

RunStepglm <- function(Train_set, Train_label, mode, classVar, direction){
  Train_label[[classVar]] <- as.numeric(as.character(Train_label[[classVar]]))
  fit_data <- as.data.frame(Train_set)
  fit_data[[classVar]] <- Train_label[[classVar]]
  
  formula_str <- paste0("`", classVar, "` ~ 1")
  full_formula_str <- paste0("`", classVar, "` ~ ", paste0("`", names(Train_set), "`", collapse = " + "))
  
  initial_model <- stats::glm(formula = as.formula(formula_str), family = "binomial", data = fit_data)
  full_model <- stats::glm(formula = as.formula(full_formula_str), family = "binomial", data = fit_data)
  
  start_model <- if(direction == "backward") full_model else initial_model
  
  fit <- stats::step(object = start_model, 
                     scope = list(lower = initial_model, upper = full_model), 
                     direction = direction, 
                     trace = 0)
  
  fit$subFeature = colnames(Train_set)
  
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(ExtractVar(fit))
}

RunNaiveBayes <- function(Train_set, Train_label, mode, classVar){
  data <- as.data.frame(Train_set)
  data[[classVar]] <- as.factor(Train_label[[classVar]])
  
  formula_str <- paste0("`", classVar, "` ~ ", paste0("`", names(Train_set), "`", collapse = " + "))
  fit <- e1071::naiveBayes(formula = as.formula(formula_str), data = data)
  
  fit$subFeature <- colnames(Train_set)
  attr(fit, "subFeature") <- colnames(Train_set)
  
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(ExtractVar(fit))
}

RunSVM <- function(Train_set, Train_label, mode, classVar){
  data <- as.data.frame(Train_set)
  data[[classVar]] <- as.factor(Train_label[[classVar]])
  
  formula_str <- paste0("`", classVar, "` ~ ", paste0("`", names(Train_set), "`", collapse = " + "))
  fit = e1071::svm(formula = as.formula(formula_str), data= data, probability = T)
  fit$subFeature = colnames(Train_set)
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(ExtractVar(fit))
}

RunLDA <- function(Train_set, Train_label, mode, classVar){
  data <- as.data.frame(Train_set)
  data[[classVar]] <- as.factor(Train_label[[classVar]])
  
  formula_str <- paste0("`", classVar, "` ~ ", paste0("`", names(Train_set), "`", collapse = " + "))
  fit = caret::train(as.formula(formula_str), data = data, method="lda", trControl = caret::trainControl(method = "cv"))
  fit$subFeature = colnames(Train_set)
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(ExtractVar(fit))
}

RunglmBoost <- function(Train_set, Train_label, mode, classVar){
  data <- cbind(Train_set, Train_label[classVar])
  data[[classVar]] <- as.factor(data[[classVar]])
  
  formula_str <- paste0("`", classVar, "` ~ ", paste0("`", names(Train_set), "`", collapse = " + "))
  fit <- mboost::glmboost(as.formula(formula_str), data = data, family = mboost::Binomial())
  cvm <- mboost::cvrisk(fit, papply = lapply, folds = mboost::cv(model.weights(fit), type = "kfold"))
  fit <- mboost::glmboost(as.formula(formula_str), data = data, family = mboost::Binomial(), control = mboost::boost_control(mstop = max(mstop(cvm), 40)))
  fit$subFeature = colnames(Train_set)
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(ExtractVar(fit))
}

RunplsRglm <- function(Train_set, Train_label, mode, classVar){
  formula_str <- paste0("`", classVar, "` ~ ", paste0("`", names(Train_set), "`", collapse = " + "))
  cv.plsRglm.res = plsRglm::cv.plsRglm(formula = as.formula(formula_str), data = cbind(Train_set, Train_label), nt=10, verbose = FALSE)
  fit <- plsRglm::plsRglm(Train_label[[classVar]], as.data.frame(Train_set), modele = "pls-glm-logistic", verbose = F, sparse = T)
  fit$subFeature = colnames(Train_set)
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(ExtractVar(fit))
}

RunRF <- function(Train_set, Train_label, mode, classVar){
  rf_nodesize = 5
  data <- cbind(Train_set, Train_label)
  data[[classVar]] <- as.factor(data[[classVar]])
  
  formula_str <- paste0("`", classVar, "` ~ ", paste0("`", names(Train_set), "`", collapse = " + "))
  fit <- randomForestSRC::rfsrc(formula = as.formula(formula_str), data = data, ntree = 1000, nodesize = rf_nodesize, importance = T, proximity = T, forest = T)
  fit$subFeature = colnames(Train_set)
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(ExtractVar(fit))
}

RunGBM <- function(Train_set, Train_label, mode, classVar){
  y_vec <- as.numeric(as.character(Train_label[[classVar]]))
  data_fit <- as.data.frame(Train_set)
  data_fit[[classVar]] <- y_vec
  
  formula_str <- paste0("`", classVar, "` ~ .")
  fit <- gbm::gbm(formula = as.formula(formula_str), data = data_fit, 
                  distribution = 'bernoulli', n.trees = 2000, 
                  interaction.depth = 3, shrinkage = 0.01, cv.folds = 5, n.cores = 1)
  
  best_iter <- gbm::gbm.perf(fit, method = "cv", plot.it = FALSE)
  fit$subFeature = colnames(Train_set)
  fit$n.trees <- best_iter
  
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(ExtractVar(fit))
}

RunXGBoost <- function(Train_set, Train_label, mode, classVar){
  y_vec <- as.numeric(as.character(Train_label[[classVar]]))
  X_mat <- as.matrix(as.data.frame(Train_set))
  
  xgb_params <- list(
    objective = "binary:logistic",
    max_depth = 2,
    learning_rate = 1,  
    nthread = 1         
  )
  
  indexes = caret::createFolds(y_vec, k = 5, list = TRUE)
  CV <- unlist(lapply(indexes, function(pt){
    dtrain = xgboost::xgb.DMatrix(data = X_mat[-pt, , drop = FALSE], label = y_vec[-pt])
    dtest  = xgboost::xgb.DMatrix(data = X_mat[pt, , drop = FALSE], label = y_vec[pt])
    evals_list <- list(train = dtrain, test = dtest)
    bst <- xgboost::xgb.train(
      params = xgb_params, data = dtrain, nrounds = 10, evals = evals_list, verbose = 0 
    )
    which.min(bst$evaluation_log$test_logloss)
  }))
  
  nround <- as.numeric(names(which.max(table(CV))))
  if(length(nround) == 0) nround <- 10
  
  d_full = xgboost::xgb.DMatrix(data = X_mat, label = y_vec)
  fit <- xgboost::xgb.train(params = xgb_params, data = d_full, nrounds = nround, verbose = 0)
  
  attr(fit, "subFeature") <- colnames(Train_set)
  
  if (mode == "Model") return(fit)
  if (mode == "Variable") return(colnames(Train_set))
}

# --- Feature Extraction ---
ExtractVar <- function(fit){
  get_feat <- function(x) {
    if (!is.null(attr(x, "subFeature"))) return(attr(x, "subFeature"))
    if (!is.null(x$subFeature)) return(x$subFeature)
    return(NULL)
  }
  
  Feature <- suppressMessages(switch(
    EXPR = class(fit)[1],
    "lognet" = rownames(coef(fit))[which(coef(fit)[, 1]!=0)],
    "glm" = names(coef(fit)),
    "svm.formula" = get_feat(fit),
    "svm" = get_feat(fit),
    "train" = fit$coefnames,
    "glmboost" = names(coef(fit)[abs(coef(fit))>0]),
    "plsRglmmodel" = rownames(fit$Coeffs)[fit$Coeffs!=0],
    "rfsrc" = {
      vimp_scores <- fit$importance
      if (!is.null(vimp_scores)) {
        selected_vars <- names(vimp_scores[vimp_scores[, 1] > 0, 1])
        if (length(selected_vars) == 0) {
          top_n <- min(5, nrow(vimp_scores))
          selected_vars <- names(sort(vimp_scores[, 1], decreasing = TRUE))[1:top_n]
        }
        return(selected_vars)
      } else {
        return(get_feat(fit))
      }
    },
    "gbm" = rownames(summary.gbm(fit, plotit = F))[summary.gbm(fit, plotit = F)$rel.inf>0],
    "xgb.Booster" = get_feat(fit),
    "naiveBayes" = get_feat(fit)
  ))
  Feature <- setdiff(Feature, c("(Intercept)", "Intercept"))
  return(Feature)
}

# --- Universal Prediction Score ---
CalPredictScore <- function(fit, new_data){
  sub_feat <- NULL
  if ("subFeature" %in% names(attributes(fit))) {
    sub_feat <- attr(fit, "subFeature")
  } else if ("subFeature" %in% names(fit)) {
    sub_feat <- fit$subFeature
  }
  
  if(is.null(sub_feat)) {
    stop("Model object does not have a 'subFeature' element.")
  }
  missing_cols <- setdiff(sub_feat, colnames(new_data))
  if (length(missing_cols) > 0) { stop(paste("Missing columns in new_data:", paste(missing_cols, collapse = ", "))) }
  new_data <- new_data[, sub_feat, drop = FALSE]
  new_data_df <- as.data.frame(new_data)
  
  RS <- suppressMessages(suppressWarnings(switch(
    EXPR = class(fit)[1],
    "lognet"         = predict(fit, type = 'response', newx = as.matrix(new_data_df)),
    "glm"            = predict(fit, type = 'response', newdata = new_data_df),
    "svm.formula"    = attr(predict(fit, new_data_df, probability = T), "probabilities")[, "1"],
    "svm"            = attr(predict(fit, new_data_df, probability = T), "probabilities")[, "1"],
    "train"          = predict(fit, new_data_df, type = "prob")[[2]],
    "glmboost"       = predict(fit, type = "response", newdata = new_data_df),
    "plsRglmmodel"   = predict(fit, type = "response", newdata = new_data_df),
    "rfsrc"          = predict(fit, new_data_df)$predicted[, "1"],
    "gbm"            = predict(fit, type = 'response', newdata = new_data_df, n.trees = fit$n.trees),
    "xgb.Booster"    = predict(fit, as.matrix(new_data_df)),
    "naiveBayes"     = predict(object = fit, type = "raw", newdata = new_data_df)[, "1"]
  )))
  RS = as.numeric(as.vector(RS))
  names(RS) = rownames(new_data_df)
  return(RS)
}

# --- Heatmap Function ---
SimpleHeatmap <- function(Metric_mat, avg_Metric, DatasetCol, barCol, cellwidth = 1, cellheight = 0.5, cluster_columns, cluster_rows){
  col_ha = ComplexHeatmap::columnAnnotation("Dataset" = colnames(Metric_mat), col = list("Dataset" = DatasetCol), show_annotation_name = F)
  row_ha = ComplexHeatmap::rowAnnotation(bar = ComplexHeatmap::anno_barplot(avg_Metric, bar_width = 0.8, border = FALSE, gp = grid::gpar(fill = barCol, col = NA), add_numbers = T, numbers_offset = grid::unit(-10, "mm"), axis_param = list(at = c(0, 0.5, 1), labels = c("0", "0.5", "1.0"), labels_rot = 0), numbers_gp = grid::gpar(fontsize = 9, col = "white"), width = grid::unit(3, "cm")), show_annotation_name = F)
  ComplexHeatmap::Heatmap(as.matrix(Metric_mat), name = "AUC/Metric", right_annotation = row_ha, top_annotation = col_ha, col = c("#4195C1", "#FFFFFF", "#CB5746"), rect_gp = grid::gpar(col = "black", lwd = 1), cluster_columns = cluster_columns, cluster_rows = cluster_rows, show_column_names = TRUE, show_row_names = TRUE, row_names_side = "left", width = grid::unit(cellwidth * ncol(Metric_mat) + 2, "cm"), height = grid::unit(cellheight * nrow(Metric_mat), "cm"), column_split = factor(colnames(Metric_mat), levels = colnames(Metric_mat)), column_title = NULL, cell_fun = function(j, i, x, y, w, h, col) { grid::grid.text(label = format(Metric_mat[i, j], digits = 3, nsmall = 3), x, y, gp = grid::gpar(fontsize = 10))})
}


# ==============================================================================
# III.UI Definition
# ==============================================================================
ui <- dashboardPage(
  dashboardHeader(title = "Interpretable ML Platform", titleWidth = 300),
  
  dashboardSidebar(
    width = 300,
    sidebarMenu(
      id = "tabs",
      menuItem("ML Workflow", tabName = "ml_main", icon = icon("robot"), startExpanded = TRUE,
               menuSubItem("1. Data & Preprocessing", tabName = "tab_setup", icon = icon("upload")),
               menuSubItem("2. Model Evaluation", tabName = "tab_evaluation", icon = icon("chart-bar")),
               menuSubItem("3. Model Deployment", tabName = "tab_deployment", icon = icon("rocket")),
               menuSubItem("4. Explainability (SHAP)", tabName = "tab_explain", icon = icon("project-diagram")),
               menuSubItem("5. External Validation", tabName = "tab_validation", icon = icon("flask-vial")),
               menuSubItem("6. Model Comparison", tabName = "tab_comparison", icon = icon("code-compare"))
      ),
 
      hr(),
      div(style = "padding: 15px;",
          downloadButton("ML101_global_download_plots", "Export All Plots (.zip)", 
                         class = "btn-warning btn-block", 
                         icon = icon("file-zipper"))
      )
    )
  ),
  
  dashboardBody(
    tabItems(
      # --- Tab 1: Setup ---
      tabItem(tabName = "tab_setup",
              h2("1. Data Import & Preprocessing"),
              fluidRow(
                box(title = "Step 1: Data Upload & Task Definition", status = "primary", solidHeader = TRUE, width = 6,
                    fileInput("ML101_setup_file_upload", "Upload Dataset (CSV/Excel)", multiple = FALSE, accept = c(".csv", ".xlsx", ".xls")),
                    hr(),
                    h4("Define Classification Task"),
                    uiOutput("ML101_setup_target_selector_ui"),
                    uiOutput("ML101_setup_target_class_def_ui"),
                    hr(),
                    uiOutput("ML101_setup_feature_selector_ui"),
                    uiOutput("ML101_setup_feature_buttons_ui")
                ),
                box(title = "Step 2: Feature Engineering (Optional)", status = "info", solidHeader = TRUE, width = 6, collapsible = TRUE,
                    p("Compute derived variables based on domain knowledge."),
                    tabsetPanel(
                      tabPanel("Ratio Variable", br(),
                               uiOutput("ML101_setup_ratio_var_num_ui"),
                               uiOutput("ML101_setup_ratio_var_den_ui"),
                               textInput("ML101_setup_ratio_var_name", "New Variable Name", placeholder = "e.g., Ratio_A_B"),
                               actionButton("ML101_setup_add_ratio_var_btn", "Add Ratio Variable", icon = icon("plus"))
                      ),
                      tabPanel("Binning Variable", br(),
                               uiOutput("ML101_setup_cat_var_selector_ui"),
                               textInput("ML101_setup_cat_var_cuts", "Cutoffs (comma separated)", placeholder = "e.g., 45, 65"),
                               textInput("ML101_setup_cat_var_name", "New Variable Name", placeholder = "e.g., Value_group"),
                               actionButton("ML101_setup_add_cat_var_btn", "Add Categorical Variable", icon = icon("plus"))
                      )
                    )
                )
              ),
              fluidRow(
                box(title = "Step 3: Data Preprocessing", status = "success", solidHeader = TRUE, width = 12,
                    column(6, selectInput("ML101_setup_imputation_method", "Imputation Method", choices = c("KNN Imputation" = "knn", "Omit rows with Missing Value" = "omit"), selected = "knn")),
                    column(6, br(), actionButton("ML101_setup_prepare_data_btn", "Start Preprocessing", icon = icon("gears"), class = "btn-primary btn-block"))
                )
              ),
              fluidRow(
                box(title = "Data Preview", status = "warning", solidHeader = TRUE, width = 12, 
                    p("Preview of the current data matrix."),
                    hr(),
                    tabsetPanel(
                      tabPanel("Preview", DTOutput("ML101_setup_data_preview_table") %>% withSpinner(color="#0dc5c1")),
                      tabPanel("Download", br(), p("Download the current raw or preprocessed dataset."),
                               downloadButton("ML101_setup_download_raw_data", "Download Raw Data (.csv)", class="btn-info"),
                               downloadButton("ML101_setup_download_processed_data", "Download Processed Data (.csv)", class="btn-success")
                      )
                    )
                )
              )
      ),
      
      # --- Tab 2: Evaluation ---
      tabItem(tabName = "tab_evaluation",
              h2("2. Automated Model Evaluation"),
              fluidRow(
                box(title = "Model Screening (Cross-Validation)", status = "primary", solidHeader = TRUE, width = 12,
                    p("Robustly evaluate combinations of feature screening and ML algorithms using cross-validation."),
                    fluidRow(
                      column(6, numericInput("ML101_eval_cv_folds", "CV Folds:", value = 5, min = 2, max = 20, step = 1)),
                      column(6, numericInput("ML101_eval_downsample_ratio", "Downsampling Ratio (Maj:Min):", value = 1, min = 0, max = 10, step = 0.5))
                    ),
                    helpText("Note: If imbalanced, setting to 1 means 1:1, 2 means Majority is 2 times Minority. 0 means keep original distribution."),
                    br(),
                    actionButton("ML101_eval_start_training_btn", "Start Automated Training", icon = icon("cogs"), class = "btn-success btn-block btn-lg")
                )
              ),
              fluidRow(
                jqui_resizable(
                  box(title = "Model Performance Dashboard", status = "info", solidHeader = TRUE, width = 12,
                      tabsetPanel(
                        id = "ML101_eval_tabs_panel",
                        tabPanel("CV Performance",
                                 uiOutput("ML101_eval_performance_plot_ui") %>% withSpinner(color="#0dc5c1"),
                                 hr(),
                                 DTOutput("ML101_eval_metrics_table") %>% withSpinner(color="#0dc5c1"),
                                 hr(),
                                 h4("Download Results"),
                                 downloadButton("ML101_eval_download_metrics", "Download Metrics Summary (.csv)", class="btn-info"),
                                 downloadButton("ML101_eval_download_cv_preds", "Download CV Predictions (.csv)", class="btn-info")
                        ),
                        tabPanel("Performance Forest Plot",
                                 fluidRow(
                                   column(8, uiOutput("ML101_eval_forest_plot_ui") %>% withSpinner(color="#0dc5c1")),
                                   column(4, 
                                          h5("Plot Settings"),
                                          numericInput("ML101_eval_forest_plot_top_n", "Show Top N Models:", value = 10, min = 1, max = 50),
                                          selectInput("ML101_eval_forest_plot_metric", "Sort by:", choices = c("AUC" = "auc_mean", "Brier" = "brier_mean", "F1" = "f1_mean")),
                                          hr(), h5("Download Image"),
                                          downloadButton("ML101_eval_download_forest_plot_btn", "Download Forest Plot")
                                   )
                                 )
                        ),
                        tabPanel("ROC Curve",
                                 fluidRow(
                                   column(8, uiOutput("ML101_eval_roc_plot_ui") %>% withSpinner(color="#0dc5c1")),
                                   column(4, uiOutput("ML101_eval_roc_model_selector_ui"), hr(), h5("Download Image"), downloadButton("ML101_eval_download_roc_plot_btn", "Download ROC Curve"))
                                 )
                        ),
                        tabPanel("Calibration Curve",
                                 fluidRow(
                                   column(8, uiOutput("ML101_eval_calib_plot_ui") %>% withSpinner(color="#0dc5c1")),
                                   column(4, uiOutput("ML101_eval_calib_model_selector_ui"), hr(), h5("Download Image"), downloadButton("ML101_eval_download_calib_plot_btn", "Download Calibration Curve"))
                                 )
                        )
                      )
                  )
                )
              )
      ),
      
      # --- Tab 3: Deployment ---
      tabItem(tabName = "tab_deployment",
              h2("3. Final Model Deployment"),
              fluidRow(
                box(title = "Select & Deploy Final Model", status = "primary", solidHeader = TRUE, width = 12,
                    column(6,
                           p("Choose the best-performing model to retrain on the full dataset and build the SHAP explainer."),
                           uiOutput("ML101_deploy_final_model_selector_ui"),
                           selectInput("ML101_deploy_shap_speed", "SHAP Analysis Speed/Accuracy",
                                       choices = c("Test (Fastest, 10 pts)" = "test",
                                                   "Fast (50 pts)" = "fast",
                                                   "Medium (150 pts)" = "medium",
                                                   "Accurate (Slow, All pts)" = "accurate"),
                                       selected = "fast"),
                           br(),
                           actionButton("ML101_deploy_finalize_model_btn", "Deploy Selected Model", icon = icon("rocket"), class = "btn-warning btn-block btn-lg"),
                           hr(),
                           uiOutput("ML101_deploy_status_ui")
                    ),
                    column(6,
                           h4("Export Project & Model"),
                           p("Save the complete workspace to restore progress later."),
                           downloadButton("ML101_deploy_save_project_btn", "Save Full Project Workspace (.rds)", class = "btn-info btn-block"),
                           br(),br(),
                           p("Download just the model object for external script usage."),
                           downloadButton("ML101_deploy_download_final_model", "Download Model Object (.rds)", class = "btn-success btn-block"),
                           br(),br(),
                           p("Download a standalone interactive Shiny calculator application containing your deployed model."),
                           downloadButton("ML101_deploy_download_prediction_app", "Download App Source Code (.zip)", class = "btn-warning btn-block")
                    )
                )
              )
      ),
      
      # --- Tab 4: Explainability ---
      tabItem(tabName = "tab_explain",
              h2("4. Explainability (SHAP)"),
              tabsetPanel(
                id = "ML101_explain_tabs_panel",
                tabPanel("Local Explanation (Instance)",
                         fluidRow(
                           box(title = "Interactive Feature Simulator", status = "info", solidHeader = TRUE, width = 12,
                               p("Input values for a new instance, or load a random training sample, to generate prediction and SHAP explanation."),
                               hr(),
                               actionButton("ML101_explain_fill_sample", "Randomly Draw a Sample", icon = icon("random"), class = "btn-info"),
                               hr(),
                               uiOutput("ML101_explain_prediction_form_ui"),
                               actionButton("ML101_explain_run_btn", "Generate Prediction & SHAP", icon = icon("magic"), class = "btn-info btn-block")
                           )
                         ),
                         fluidRow(
                           jqui_resizable(
                             box(title = "Attribution: Waterfall Plot", status = "success", solidHeader = TRUE, width=6,
                                 uiOutput("ML101_explain_prediction_result_ui"),
                                 uiOutput("ML101_explain_interpretation_ui"),
                                 hr(),
                                 uiOutput("ML101_explain_waterfall_plot_ui") %>% withSpinner(color="#0dc5c1")
                             )
                           ),
                           jqui_resizable(
                             box(title = "Attribution: Force Plot", status = "success", solidHeader = TRUE, width = 6,
                                 uiOutput("ML101_explain_force_plot_ui") %>% withSpinner(color="#0dc5c1")
                             )
                           )
                         )
                ),
                tabPanel("Global Feature Importance",
                         fluidRow(
                           jqui_resizable(
                             box(title = "Overall Feature Contribution", status = "primary", solidHeader = TRUE, width = 12,
                                 tabsetPanel(
                                   tabPanel("SHAP Beeswarm Plot", p("Reveals all feature importances, impact directions, and value distributions."), uiOutput("ML101_explain_beeswarm_plot_ui") %>% withSpinner(color="#0dc5c1")),
                                   tabPanel("SHAP Bar Plot", p("Shows the mean absolute impact magnitude for each feature."), uiOutput("ML101_explain_barplot_ui") %>% withSpinner(color="#0dc5c1")),
                                   tabPanel("Data Export", br(), p("Export global SHAP matrix and importance rankings."),
                                            downloadButton("ML101_explain_download_shap_values", "Export SHAP Values Matrix (.csv)", class="btn-info"),
                                            downloadButton("ML101_explain_download_shap_importance", "Export Feature Importance (.csv)", class="btn-info")
                                   )
                                 )
                             )
                           )
                         )
                ),
                tabPanel("Feature Dependence",
                         fluidRow(
                           jqui_resizable(
                             box(title = "SHAP Dependence Plot", status = "primary", solidHeader = TRUE, width = 12,
                                 p("Observe how feature values change their SHAP contribution to find thresholds and non-linear interactions."),
                                 uiOutput("ML101_explain_dependence_selector_ui"),
                                 hr(),
                                 uiOutput("ML101_explain_dependence_plot_ui") %>% withSpinner(color="#0dc5c1")
                             )
                           )
                         )
                ),
                tabPanel("Multi-Feature Heatmap",
                         fluidRow(
                           jqui_resizable(
                             box(title = "Global Sample Stratification", status = "primary", solidHeader = TRUE, width = 12,
                                 p("Samples ordered by prediction probability, revealing global feature patterns between high and low risk instances."),
                                 hr(),
                                 uiOutput("ML101_explain_heatmap_ui") %>% withSpinner(color="#0dc5c1")
                             )
                           )
                         )
                )
              )
      ),
      
      # --- Tab 5: Validation ---
      tabItem(tabName = "tab_validation",
              h2("5. External Validation"),
              fluidRow(
                box(title = "1. Upload Files", status = "primary", solidHeader = TRUE, width = 12,
                    column(6, fileInput("ML101_val_load_project_file", "Upload Saved Project (.rds)", accept = c(".rds"))),
                    column(6, fileInput("ML101_val_upload_data", "Upload Test Dataset (CSV/Excel)", accept = c(".csv", ".xlsx", ".xls")))
                )
              ),
              fluidRow(
                box(title = "2. Execute Inference & Evaluation", status = "success", solidHeader = TRUE, width = 12,
                    actionButton("ML101_val_start_btn", "Start Validation", icon = icon("play-circle"), class = "btn-success btn-block btn-lg")
                )
              ),
              fluidRow(
                jqui_resizable(
                  box(title = "Validation Report", status = "info", solidHeader = TRUE, width = 12,
                      tabsetPanel(
                        id = "ML101_validation_tabs_panel",
                        tabPanel("ROC Curve", uiOutput("ML101_val_roc_plot_ui") %>% withSpinner(), h4("AUC (95% CI)"), verbatimTextOutput("ML101_val_roc_metrics") %>% withSpinner()),
                        tabPanel("PR Curve", uiOutput("ML101_val_pr_plot_ui") %>% withSpinner(), h4("PR-AUC"), verbatimTextOutput("ML101_val_pr_auc") %>% withSpinner()),
                        tabPanel("Calibration Curve", uiOutput("ML101_val_calib_plot_ui") %>% withSpinner()),
                        tabPanel("Prediction Distribution", uiOutput("ML101_val_score_dist_plot_ui") %>% withSpinner()),
                        tabPanel("Download", br(), downloadButton("ML101_val_download_predictions", "Download Validation Predictions (.csv)", class="btn-info"))
                      )
                  )
                )
              )
      ),
      
      # --- Tab 6: Comparison ---
      tabItem(tabName = "tab_comparison",
              h2("6. Model Comparison"),
              fluidRow(
                box(title = "Load Model 1", status = "primary", width = 6, fileInput("ML101_comp_load_model1", "Upload 1st Project (.rds)", accept = ".rds")),
                box(title = "Load Model 2", status = "primary", width = 6, fileInput("ML101_comp_load_model2", "Upload 2nd Project (.rds)", accept = ".rds"))
              ),
              fluidRow(
                box(title = "Execute Comparison", status = "success", width = 12, actionButton("ML101_comp_start_btn", "Start Comparison", icon = icon("balance-scale"), class = "btn-success btn-block"))
              ),
              fluidRow(
                jqui_resizable(
                  box(title = "Comparison Results", status = "info", solidHeader = TRUE, width = 12,
                      tabsetPanel(
                        id = "ML101_comparison_tabs_panel",
                        tabPanel("Metrics Comparison", 
                                 DTOutput("ML101_comp_metrics_table") %>% withSpinner(),
                                 gt::gt_output("ML101_comp_stats_table") %>% withSpinner(),
                                 hr(),
                                 h4("Export Data"),
                                 downloadButton("ML101_comp_download_metrics", "Download Metrics Comparison (.csv)", class="btn-info"),
                                 downloadButton("ML101_comp_download_stats", "Download Stats Tests (.csv)", class="btn-info")
                        ),
                        tabPanel("Feature Importance Shift", fluidRow(column(6, uiOutput("ML101_comp_imp_plot1_ui") %>% withSpinner()), column(6, uiOutput("ML101_comp_imp_plot2_ui") %>% withSpinner()))),
                        tabPanel("Dependence Threshold Shift", uiOutput("ML101_comp_dep_selector_ui"), hr(), fluidRow(column(6, uiOutput("ML101_comp_dep_plot1_ui") %>% withSpinner()), column(6, uiOutput("ML101_comp_dep_plot2_ui") %>% withSpinner())))
                      )
                  )
                )
              )
      )
    )
  )
)

# ==============================================================================
# IV. Server Logic
# ==============================================================================
server <- function(input, output, session) {
  
  options(shiny.maxRequestSize = 500 * 1024^2)
  
  rv <- reactiveValues(
    raw_data = NULL, processed_data = NULL, recipe = NULL, target_var = NULL, feature_vars = NULL,
    cv_results = NULL, cv_predictions = NULL,
    deployed_model_fit = NULL, deployed_model_name = NULL,
    shapviz_global = NULL, dalex_explainer = NULL, shapviz_individual = NULL,
    prediction_score = NULL, prediction_error = NULL,
    val_project_data = NULL, val_raw_data = NULL, val_results = NULL,
    decision_threshold = 0.5,
    comp_model1_data = NULL, comp_model2_data = NULL, comp_metrics = NULL, comp_stats = NULL,
    stats_baseline_tbl = NULL, stats_regression_res = NULL, stats_rcs_plot = NULL, stats_rcs_anova = NULL,
    plot_objects = list(),
    data_to_download = list()
  )
  
  # ============================================================================
  # --- Setup (ML101_setup_*) ---
  # ============================================================================
  
  observeEvent(input$ML101_setup_file_upload, {
    req(input$ML101_setup_file_upload)
    file_path <- input$ML101_setup_file_upload$datapath
    file_ext <- tools::file_ext(input$ML101_setup_file_upload$name)
    data <- tryCatch({
      switch(file_ext,
             csv = vroom::vroom(file_path, delim = ",", locale = locale(encoding = "UTF-8")),
             xls = readxl::read_excel(file_path),
             xlsx = readxl::read_excel(file_path),
             stop("Unsupported format."))
    }, error = function(e) {
      showNotification(paste("File Error:", e$message), type = "error")
      return(NULL)
    })
    if (!is.null(data)) {
      rv$raw_data <- data %>% janitor::clean_names()
      showNotification("Data uploaded and names cleaned.", type = "message")
    }
  })
  
  output$ML101_setup_target_selector_ui <- renderUI({
    req(rv$raw_data)
    selectInput("ML101_setup_target_var", "1. Select Target Variable", choices = names(rv$raw_data))
  })
  
  output$ML101_setup_target_class_def_ui <- renderUI({
    req(rv$raw_data, input$ML101_setup_target_var)
    target_col <- input$ML101_setup_target_var
    uniq_vals <- na.omit(unique(rv$raw_data[[target_col]]))
    
    if(length(uniq_vals) > 10) {
      return(helpText(style="color:red;", "Warning: Target has >10 unique values. Not ideal for binary classification."))
    }
    
    tagList(
      fluidRow(
        column(6, selectInput("ML101_setup_pos_class", "2. Define Positive Class (1)", choices = uniq_vals, selected = uniq_vals[2])),
        column(6, selectInput("ML101_setup_neg_class", "3. Define Negative Class (0)", choices = uniq_vals, selected = uniq_vals[1]))
      ),
      helpText("Note: Other classes will be automatically filtered out.")
    )
  })
  
  output$ML101_setup_feature_selector_ui <- renderUI({
    req(rv$raw_data, input$ML101_setup_target_var)
    feature_choices <- setdiff(names(rv$raw_data), input$ML101_setup_target_var)
    selectizeInput("ML101_setup_feature_vars", "4. Select Feature Variables", 
                   choices = feature_choices, selected = feature_choices, multiple = TRUE,
                   options = list(plugins = list('remove_button')))
  })
  
  output$ML101_setup_feature_buttons_ui <- renderUI({
    req(rv$raw_data)
    tagList(
      actionButton("ML101_setup_select_all_features", "Select All Features", icon = icon("check-square"), class="btn-sm btn-info"),
      actionButton("ML101_setup_clear_all_features", "Clear Selection", icon = icon("square"), class="btn-sm btn-warning")
    )
  })
  
  observeEvent(input$ML101_setup_select_all_features, {
    req(rv$raw_data, input$ML101_setup_target_var)
    feature_choices <- setdiff(names(rv$raw_data), input$ML101_setup_target_var)
    updateSelectizeInput(session, "ML101_setup_feature_vars", selected = feature_choices)
  })
  
  observeEvent(input$ML101_setup_clear_all_features, {
    updateSelectizeInput(session, "ML101_setup_feature_vars", selected = character(0))
  })
  
  output$ML101_setup_ratio_var_num_ui <- renderUI({
    req(rv$raw_data)
    numeric_vars <- names(rv$raw_data)[sapply(rv$raw_data, is.numeric)]
    selectInput("ML101_setup_ratio_var_numerator", "Numerator", choices = numeric_vars)
  })
  
  output$ML101_setup_ratio_var_den_ui <- renderUI({
    req(rv$raw_data)
    numeric_vars <- names(rv$raw_data)[sapply(rv$raw_data, is.numeric)]
    selectInput("ML101_setup_ratio_var_denominator", "Denominator", choices = numeric_vars)
  })
  
  output$ML101_setup_cat_var_selector_ui <- renderUI({
    req(rv$raw_data)
    numeric_vars <- names(rv$raw_data)[sapply(rv$raw_data, is.numeric)]
    selectInput("ML101_setup_categorical_var_to_bin", "Continuous Variable to Bin", choices = numeric_vars)
  })
  
  observeEvent(input$ML101_setup_add_ratio_var_btn, {
    req(rv$raw_data, input$ML101_setup_ratio_var_numerator, input$ML101_setup_ratio_var_denominator, input$ML101_setup_ratio_var_name)
    if (input$ML101_setup_ratio_var_name == "") { showNotification("Empty name.", type = "error"); return() }
    if (input$ML101_setup_ratio_var_name %in% names(rv$raw_data)) { showNotification("Name exists.", type = "error"); return() }
    if (!grepl("^[a-zA-Z0-9_.]*$", input$ML101_setup_ratio_var_name)) { showNotification("Invalid chars.", type = "error"); return() }
    if (input$ML101_setup_ratio_var_numerator == input$ML101_setup_ratio_var_denominator) { showNotification("Same num and den.", type = "error"); return() }
    if (any(rv$raw_data[[input$ML101_setup_ratio_var_denominator]] == 0, na.rm = TRUE)) {
      showModal(modalDialog(
        title = "Warning: Zeros in Denominator", "May produce Inf. Proceed?",
        footer = tagList(modalButton("Cancel"), actionButton("ML101_setup_proceed_ratio_calc", "Proceed", class = "btn-danger"))
      ))
    } else { perform_ratio_calculation() }
  })
  
  perform_ratio_calculation <- function() {
    tryCatch({
      rv$raw_data <- rv$raw_data %>% mutate(!!sym(input$ML101_setup_ratio_var_name) := .data[[input$ML101_setup_ratio_var_numerator]] / .data[[input$ML101_setup_ratio_var_denominator]])
      showNotification(paste("Ratio Variable Created:", input$ML101_setup_ratio_var_name), type = "message")
      updateTextInput(session, "ML101_setup_ratio_var_name", value = "")
    }, error = function(e) { showNotification(paste("Error:", e$message), type = "error") })
  }
  
  observeEvent(input$ML101_setup_proceed_ratio_calc, { perform_ratio_calculation(); removeModal() })
  
  observeEvent(input$ML101_setup_add_cat_var_btn, {
    req(rv$raw_data, input$ML101_setup_categorical_var_to_bin, input$ML101_setup_cat_var_cuts, input$ML101_setup_cat_var_name)
    if (input$ML101_setup_cat_var_name == "") { showNotification("Empty name.", type = "error"); return() }
    if (input$ML101_setup_cat_var_name %in% names(rv$raw_data)) { showNotification("Name exists.", type = "error"); return() }
    if (!grepl("^[a-zA-Z0-9_.]*$", input$ML101_setup_cat_var_name)) { showNotification("Invalid chars.", type = "error"); return() }
    tryCatch({
      cutoffs <- as.numeric(trimws(strsplit(input$ML101_setup_cat_var_cuts, ",")[[1]]))
      if (any(is.na(cutoffs)) || length(cutoffs) == 0) { showNotification("Invalid cutoffs.", type = "error"); return() }
      rv$raw_data <- rv$raw_data %>% mutate(!!sym(input$ML101_setup_cat_var_name) := cut(.data[[input$ML101_setup_categorical_var_to_bin]], breaks = c(-Inf, sort(cutoffs), Inf), right = FALSE))
      showNotification(paste("Binning Variable Created:", input$ML101_setup_cat_var_name), type = "message")
      updateTextInput(session, "ML101_setup_cat_var_name", value = ""); updateTextInput(session, "ML101_setup_cat_var_cuts", value = "")
    }, error = function(e) { showNotification(paste("Error:", e$message), type = "error") })
  })
  
  observeEvent(input$ML101_setup_prepare_data_btn, {
    req(rv$raw_data, input$ML101_setup_target_var, input$ML101_setup_imputation_method)
    
    if(is.null(input$ML101_setup_feature_vars) || length(input$ML101_setup_feature_vars) == 0) {
      showNotification("Please select at least one feature!", type = "warning")
      return()
    }
    
    if(is.null(input$ML101_setup_pos_class) || is.null(input$ML101_setup_neg_class)) {
      showNotification("Please define positive and negative classes!", type = "warning")
      return()
    }
    
    if(input$ML101_setup_pos_class == input$ML101_setup_neg_class) {
      showNotification("Error: Positive and Negative classes cannot be the same!", type = "error")
      return()
    }
    
    withProgress(message = 'Preprocessing Data', value = 0.3, {
      tryCatch({
        target_col_name <- input$ML101_setup_target_var
        pos_val <- trimws(as.character(input$ML101_setup_pos_class))
        neg_val <- trimws(as.character(input$ML101_setup_neg_class))
        
        df_selected <- rv$raw_data %>% dplyr::select(all_of(c(target_col_name, input$ML101_setup_feature_vars)))
        
        target_vec <- trimws(as.character(df_selected[[target_col_name]]))
        valid_idx <- target_vec %in% c(pos_val, neg_val)
        
        df_selected <- df_selected[valid_idx, , drop = FALSE]
        rv$raw_data <- rv$raw_data[valid_idx, , drop = FALSE]
        
        if(nrow(df_selected) == 0) {
          stop("0 rows remaining after filtering. Check classes.")
        }
        
        y_vals <- trimws(as.character(df_selected[[target_col_name]]))
        df_selected[[target_col_name]] <- ifelse(y_vals == pos_val, 1, 0)
        
        if (input$ML101_setup_imputation_method == "omit") {
          complete_idx <- complete.cases(df_selected)
          df_selected <- df_selected[complete_idx, , drop = FALSE]
          rv$raw_data <- rv$raw_data[complete_idx, , drop = FALSE]
          rec <- recipe(df_selected, formula = as.formula(paste0("`", target_col_name, "` ~ .")))
        } else {
          rec <- recipe(df_selected, formula = as.formula(paste0("`", target_col_name, "` ~ ."))) %>%
            step_impute_knn(all_predictors(), neighbors = 5)
        }
      
        rec <- rec %>%
          step_other(all_nominal_predictors(), threshold = 0.05, other = "other_level") %>%
          step_dummy(all_nominal_predictors()) %>%
          step_normalize(all_numeric_predictors()) %>%
          step_zv(all_predictors())
        
        rv$unprepped_recipe <- rec
        rv$filtered_raw_data <- df_selected
        
        prep_rec <- prep(rec, training = df_selected)
        processed_data <- bake(prep_rec, new_data = NULL)  
        
        
        
        rv$recipe <- prep_rec
        rv$processed_data <- processed_data
        rv$target_var <- make.names(target_col_name)
        rv$feature_vars <- setdiff(colnames(processed_data), rv$target_var)
        
        showNotification("Preprocessing Success!", type = "message")
        updateTabItems(session, "tabs", "tab_evaluation")
      }, error = function(e) { showNotification(paste("Error:", e$message), type = "error") })
    })
  })
  
  output$ML101_setup_data_preview_table <- renderDT({
    req(rv$raw_data)
    datatable(rv$raw_data, options = list(scrollX = TRUE, pageLength = 5), selection = 'none')
  })
  
  output$ML101_setup_download_raw_data <- downloadHandler(
    filename = function() { "current_raw_data.csv" },
    content = function(file) { req(rv$raw_data); write.csv(rv$raw_data, file, row.names = FALSE) }
  )
  output$ML101_setup_download_processed_data <- downloadHandler(
    filename = function() { "preprocessed_data.csv" },
    content = function(file) { req(rv$data_to_download$processed_data); write.csv(rv$data_to_download$processed_data, file, row.names = FALSE) }
  )
  
  # ============================================================================
  # --- Evaluation (ML101_eval_*) ---
  # ============================================================================
  
  observeEvent(input$ML101_eval_start_training_btn, {
    req(rv$processed_data, rv$target_var, input$ML101_eval_cv_folds, input$ML101_eval_downsample_ratio)
    
    ratio <- as.numeric(input$ML101_eval_downsample_ratio)
    withProgress(message = 'Running CV...', value = 0, {
      tryCatch({
        classVar <- rv$target_var
        data_full <- rv$filtered_raw_data
        incProgress(0.05, detail = paste0("Creating ", input$ML101_eval_cv_folds, "-folds..."))
        set.seed(123)
        folds <- vfold_cv(data_full, v = input$ML101_eval_cv_folds, strata = all_of(classVar))
        methods <- c("Lasso+Stepglm[both]", "SVM", "glmBoost+SVM", "Ridge", "Lasso+SVM", "glmBoost+Ridge", "Enet[alpha=0.1]", "glmBoost+Enet[alpha=0.1]", "Enet[alpha=0.2]", "Enet[alpha=0.3]", "glmBoost+Enet[alpha=0.3]", "glmBoost+Enet[alpha=0.2]", "Enet[alpha=0.4]", "glmBoost+Enet[alpha=0.4]", "Lasso+glmBoost", "Enet[alpha=0.5]", "glmBoost", "glmBoost+Enet[alpha=0.5]", "Enet[alpha=0.6]", "glmBoost+Enet[alpha=0.6]", "glmBoost+Enet[alpha=0.7]", "glmBoost+Enet[alpha=0.8]", "Enet[alpha=0.8]", "Enet[alpha=0.9]", "Lasso", "Enet[alpha=0.7]", "glmBoost+Enet[alpha=0.9]", "glmBoost+Lasso", "Lasso+plsRglm", "glmBoost+plsRglm", "glmBoost+Stepglm[forward]", "Lasso+Stepglm[forward]", "RF+SVM", "Stepglm[forward]", "plsRglm", "RF+Ridge", "RF+Enet[alpha=0.1]", "RF+plsRglm", "RF+Stepglm[forward]", "RF+Enet[alpha=0.2]", "RF+Enet[alpha=0.3]", "RF+Enet[alpha=0.6]", "RF+Lasso", "RF+Enet[alpha=0.7]", "RF+Enet[alpha=0.5]", "RF+glmBoost", "RF+Enet[alpha=0.9]", "RF+Enet[alpha=0.4]", "RF+Enet[alpha=0.8]", "RF+Stepglm[both]", "RF+Stepglm[backward]", "Stepglm[both]+Ridge", "Stepglm[backward]+Ridge", "Stepglm[both]+plsRglm", "Stepglm[backward]+plsRglm", "Stepglm[both]+Enet[alpha=0.9]", "Stepglm[backward]+Enet[alpha=0.9]", "Stepglm[both]+Enet[alpha=0.1]", "Stepglm[backward]+Enet[alpha=0.1]", "Stepglm[both]+Enet[alpha=0.8]", "Stepglm[backward]+Enet[alpha=0.8]", "Stepglm[both]+Enet[alpha=0.2]", "Stepglm[backward]+Enet[alpha=0.2]", "Stepglm[both]+Lasso", "Stepglm[backward]+Lasso", "Stepglm[both]+Enet[alpha=0.6]", "Stepglm[backward]+Enet[alpha=0.6]", "glmBoost+GBM", "Stepglm[both]+Enet[alpha=0.7]", "Stepglm[backward]+Enet[alpha=0.7]", "Lasso+Stepglm[backward]", "Stepglm[both]", "Stepglm[backward]", "glmBoost+Stepglm[both]", "glmBoost+Stepglm[backward]", "Stepglm[both]+Enet[alpha=0.4]", "Stepglm[backward]+Enet[alpha=0.4]", "Stepglm[both]+Enet[alpha=0.3]", "Stepglm[backward]+Enet[alpha=0.3]", "Stepglm[both]+glmBoost", "Stepglm[backward]+glmBoost", "Stepglm[both]+Enet[alpha=0.5]", "Stepglm[backward]+Enet[alpha=0.5]", "glmBoost+RF", "RF", "Lasso+GBM", "RF+GBM", "GBM", "Stepglm[both]+SVM", "Stepglm[backward]+SVM", "Lasso+RF", "Stepglm[both]+GBM", "Stepglm[backward]+GBM", "Stepglm[both]+RF", "LDA", "glmBoost+LDA", "RF+LDA", "Stepglm[both]+LDA", "Stepglm[backward]+LDA", "Lasso+LDA", "Stepglm[backward]+RF", "XGBoost", "Lasso+XGBoost", "glmBoost+XGBoost", "RF+XGBoost", "Stepglm[both]+XGBoost", "Stepglm[backward]+XGBoost", "NaiveBayes", "Lasso+NaiveBayes", "glmBoost+NaiveBayes", "RF+NaiveBayes", "Stepglm[both]+NaiveBayes", "Stepglm[backward]+NaiveBayes")
        cv_results_list <- list()
        classification_metrics <- yardstick::metric_set(yardstick::accuracy, yardstick::precision, yardstick::recall, yardstick::f_meas)
        total_steps <- nrow(folds) * length(methods)
        progress_counter <- 0
        
        for (i in 1:nrow(folds)) {
          train_data_raw <- analysis(folds$splits[[i]])
          test_data_raw <- assessment(folds$splits[[i]])
          
          fold_rec <- prep(rv$unprepped_recipe, training = train_data_raw)
          train_data <- bake(fold_rec, new_data = NULL)
          test_data <- bake(fold_rec, new_data = test_data_raw)
          
          if (!is.na(ratio) && ratio > 0) {
            pos_data <- train_data[train_data[[classVar]] == 1, ]
            neg_data <- train_data[train_data[[classVar]] == 0, ]
            
            if (nrow(pos_data) <= nrow(neg_data)) {
              minority_data <- pos_data
              majority_data <- neg_data
            } else {
              minority_data <- neg_data
              majority_data <- pos_data
            }
            
            target_majority_n <- min(nrow(majority_data), round(nrow(minority_data) * ratio))
            
            set.seed(123 + i)
            majority_downsampled <- majority_data[sample(nrow(majority_data), target_majority_n), ]
            
            train_data <- rbind(minority_data, majority_downsampled)
            train_data <- train_data[sample(nrow(train_data)), ]
          }
          
          Train_label <- train_data[, classVar, drop = FALSE]
          Train_set <- train_data[, setdiff(names(train_data), classVar), drop = FALSE]
          Test_label <- test_data[, classVar, drop = FALSE]
          Test_set <- test_data[, setdiff(names(test_data), classVar), drop = FALSE]
          
          preTrain.method <- unique(unlist(lapply(strsplit(methods, "\\+"), function(x) x[1])))
          preTrain.var <- list()
          for (method in preTrain.method) {
            if(!grepl("\\+", method)){
              preTrain.var[[method]] <- RunML(method = method, Train_set = Train_set, Train_label = Train_label, mode = "Variable", classVar = classVar)
            }
          }
          preTrain.var[["simple"]] <- colnames(Train_set)
          
          for (method_name in methods) {
            progress_counter <- progress_counter + 1
            incProgress(amount = 1 / total_steps, detail = paste0("Fold ", i, " (of ", nrow(folds), "): ", method_name))
            
            method_parts <- strsplit(method_name, "\\+")[[1]]
            var_select_method <- if(length(method_parts) == 1) "simple" else method_parts[1]
            model_build_method <- if(length(method_parts) == 1) method_parts[1] else method_parts[2]
            selected_vars <- preTrain.var[[var_select_method]]
            
            if (length(selected_vars) > 1) {
              current_train_set <- Train_set[, selected_vars, drop=FALSE]
              current_test_set <- Test_set[, selected_vars, drop=FALSE]
              model_fit <- RunML(method = model_build_method, Train_set = current_train_set, Train_label = Train_label, mode = "Model", classVar = classVar)
              
              if (!is.null(model_fit)) {
                pred_scores <- CalPredictScore(fit = model_fit, new_data = current_test_set)
                roc_obj <- pROC::roc(response = Test_label[[classVar]], predictor = pred_scores, quiet = TRUE)
                auc_val <- as.numeric(pROC::auc(roc_obj))
                brier_val <- mean((pred_scores - Test_label[[classVar]])^2)
                pred_df_for_metrics <- data.frame(truth = factor(Test_label[[classVar]], levels = c(0, 1)), estimate = factor(ifelse(pred_scores > 0.5, 1, 0), levels = c(0, 1)))
                class_metrics_vals <- classification_metrics(pred_df_for_metrics, truth = truth, estimate = estimate)
                cv_results_list[[length(cv_results_list) + 1]] <- data.frame(model = method_name, fold = i, auc = auc_val, brier = brier_val, accuracy = class_metrics_vals$.estimate[class_metrics_vals$.metric == "accuracy"], precision = class_metrics_vals$.estimate[class_metrics_vals$.metric == "precision"], recall = class_metrics_vals$.estimate[class_metrics_vals$.metric == "recall"], f1 = class_metrics_vals$.estimate[class_metrics_vals$.metric == "f_meas"], predictions = I(list(data.frame(pred = pred_scores, obs = Test_label[[classVar]]))))
              }
            }
          }
        }
        
        incProgress(amount = 0.05, detail = "Aggregating Results...")
        all_cv_results <- bind_rows(cv_results_list)
        agg_results <- all_cv_results %>% group_by(model) %>% summarise(across(c(auc, brier, accuracy, precision, recall, f1), list(mean = ~mean(.x, na.rm = TRUE), sd = ~sd(.x, na.rm = TRUE))), .groups = 'drop') %>% arrange(desc(auc_mean))
        n_before_filter <- nrow(agg_results)
        agg_results_filtered <- agg_results %>% filter(auc_mean > 0.5)
        n_after_filter <- nrow(agg_results_filtered)
        if(n_after_filter < n_before_filter) {
          showNotification(paste(n_before_filter - n_after_filter, "Models filtered (AUC <= 0.5)."), type = "warning", duration = 8)
        }
        rv$cv_results <- agg_results_filtered
        rv$cv_predictions <- all_cv_results
        
        rv$data_to_download$cv_metrics_summary <- agg_results_filtered
        rv$data_to_download$cv_all_folds_predictions <- all_cv_results %>% unnest(predictions)
        
        showNotification("CV Complete!", type = "message", duration = 5)
        updateTabItems(session, "tabs", "tab_deployment")
      }, error = function(e) {
        showNotification(paste("Error:", e$message), type = "error", duration = 10)
      })
    })
  })
  
  output$ML101_eval_metrics_table <- renderDT({
    req(rv$cv_results)
    display_df <- rv$cv_results %>% dplyr::select(model, auc_mean, auc_sd, brier_mean, brier_sd, accuracy_mean, accuracy_sd, precision_mean, precision_sd, recall_mean, recall_sd, f1_mean, f1_sd)
    names(display_df) <- c("Model Ensemble", "AUC (Mean)", "AUC (SD)", "Brier (Mean)", "Brier (SD)", "Accuracy (Mean)", "Accuracy (SD)", "Precision (Mean)", "Precision (SD)", "Recall (Mean)", "Recall (SD)", "F1 (Mean)", "F1 (SD)")
    datatable(display_df, rownames = FALSE, options = list(scrollX = TRUE, pageLength = 10, order = list(list(1, 'desc'))), caption = htmltools::tags$caption(style = 'caption-side: top; text-align: left;', 'CV Metrics Mean and SD.')) %>% formatRound(columns = 2:13, digits = 3)
  })
  
  output$ML101_eval_performance_plot_ui <- renderUI({
    if (is.null(rv$cv_results) || nrow(rv$cv_results) == 0) {
      h4("No models with AUC > 0.5.", style="color:red; text-align:center; margin-top: 20px;")
    } else {
      plot_height <- max(400, 250 + nrow(rv$cv_results) * 20)
      plotOutput("ML101_eval_performance_plot", height = paste0(plot_height, "px"))
    }
  })
  
  output$ML101_eval_performance_plot <- renderPlot({
    req(rv$cv_results, nrow(rv$cv_results) > 0)
    plot_data <- rv$cv_results %>% dplyr::select(model, auc_mean, brier_mean, f1_mean) %>% arrange(desc(auc_mean)) %>% tibble::column_to_rownames("model")
    colnames(plot_data) <- c("AUC", "Brier", "F1")
    SimpleHeatmap(Metric_mat = plot_data, avg_Metric = plot_data$AUC, DatasetCol = c("AUC" = "#377EB8", "Brier" = "#4DAF4A", "F1" = "#984EA3"), barCol = "steelblue", cluster_columns = FALSE, cluster_rows = FALSE)
  })
  
  output$ML101_eval_download_metrics <- downloadHandler(
    filename = function() { "cv_metrics_summary.csv" },
    content = function(file) { req(rv$data_to_download$cv_metrics_summary); write.csv(rv$data_to_download$cv_metrics_summary, file, row.names = FALSE) }
  )
  output$ML101_eval_download_cv_preds <- downloadHandler(
    filename = function() { "cv_all_predictions.csv" },
    content = function(file) { req(rv$data_to_download$cv_all_folds_predictions); write.csv(rv$data_to_download$cv_all_folds_predictions, file, row.names = FALSE) }
  )
  
  forest_plot_object <- reactive({
    req(rv$cv_results, input$ML101_eval_forest_plot_top_n, input$ML101_eval_forest_plot_metric)
    sort_desc <- if (input$ML101_eval_forest_plot_metric == "brier_mean") FALSE else TRUE
    plot_data <- rv$cv_results %>%
      arrange(if(sort_desc) desc(!!sym(input$ML101_eval_forest_plot_metric)) else !!sym(input$ML101_eval_forest_plot_metric)) %>%
      slice_head(n = as.numeric(input$ML101_eval_forest_plot_top_n)) %>%
      dplyr::select(model, mean = !!sym(input$ML101_eval_forest_plot_metric), sd = !!sym(sub("_mean", "_sd", input$ML101_eval_forest_plot_metric))) %>%
      mutate(conf_low = mean - 1.96 * sd, conf_high = mean + 1.96 * sd, model = forcats::fct_reorder(model, mean))
    metric_label <- case_when(input$ML101_eval_forest_plot_metric == "auc_mean"~"AUC", input$ML101_eval_forest_plot_metric == "brier_mean"~"Brier Score", input$ML101_eval_forest_plot_metric == "f1_mean"~"F1 Score", TRUE~input$ML101_eval_forest_plot_metric)
    p <- ggplot(plot_data, aes(x = mean, y = model)) +
      geom_errorbarh(aes(xmin = conf_low, xmax = conf_high), height = 0.3, color = "gray") +
      geom_point(size = 4, color = "blue") +
      labs(title = "CV Performance Forest Plot", subtitle = paste("Dots represent mean,", metric_label, "Lines represent 95% CI"), x = metric_label, y = "Model Ensemble") +
      theme_minimal(base_size = 14) + theme(panel.grid.major.y = element_blank())
    if (input$ML101_eval_forest_plot_metric == "auc_mean") { p <- p + geom_vline(xintercept = 0.5, linetype = "dashed", color = "red") + scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.1)) }
    return(p)
  })
  
  output$ML101_eval_forest_plot_ui <- renderUI({ req(rv$cv_results); plotOutput("ML101_eval_cv_forest_plot", height = "600px") })
  output$ML101_eval_cv_forest_plot <- renderPlot({ p <- forest_plot_object(); rv$plot_objects$forest <- p; print(p) })
  
  output$ML101_eval_roc_model_selector_ui <- renderUI({
    if (is.null(rv$cv_results) || nrow(rv$cv_results) == 0) { p("No models.") } else { selectInput("ML101_eval_selected_roc_model", "Select Model", choices = rv$cv_results$model) }
  })
  
  roc_plot_object <- reactive({
    req(input$ML101_eval_selected_roc_model, rv$cv_predictions, rv$cv_results)
    model_preds <- rv$cv_predictions %>% filter(model == input$ML101_eval_selected_roc_model)
    roc_list <- lapply(1:nrow(model_preds), function(i) { df <- model_preds$predictions[[i]]; pROC::roc(response = df$obs, predictor = df$pred, quiet = TRUE) })
    roc_data_list <- lapply(seq_along(roc_list), function(i) { coords(roc_list[[i]], "all", ret = c("threshold", "specificity", "sensitivity")) %>% mutate(name = as.character(i)) })
    roc_data_df <- bind_rows(roc_data_list)
    spec_grid <- seq(0, 1, length.out = 201)
    sens_matrix <- sapply(roc_list, function(r) { coords(r, x = spec_grid, input = "specificity", ret = "sensitivity")$sensitivity })
    mean_sens <- rowMeans(sens_matrix, na.rm = TRUE)
    mean_roc_data <- data.frame(specificity = spec_grid, sensitivity = mean_sens)
    model_stats <- rv$cv_results %>% filter(model == input$ML101_eval_selected_roc_model)
    auc_mean <- model_stats$auc_mean; auc_sd <- model_stats$auc_sd
    p <- ggplot() +
      geom_line(data = roc_data_df, aes(x = 1 - specificity, y = sensitivity, group = name), color = "grey80", linetype = 2) +
      geom_line(data = mean_roc_data, aes(x = 1 - specificity, y = sensitivity), color = "red", size = 1.5) +
      geom_segment(aes(x = 0, xend = 1, y = 0, yend = 1), color="grey", linetype="dashed") + coord_equal() + theme_minimal(base_size = 14) +
      labs(title = paste("ROC Curve:", input$ML101_eval_selected_roc_model), subtitle = paste0("Mean AUC = ", round(auc_mean, 3), " (SD = ", round(auc_sd, 3), ")"), x = "1 - Specificity", y = "Sensitivity")
    return(p)
  })
  
  output$ML101_eval_roc_plot_ui <- renderUI({ req(input$ML101_eval_selected_roc_model); plotOutput("ML101_eval_roc_plot", height="500px") })
  output$ML101_eval_roc_plot <- renderPlot({ p <- roc_plot_object(); rv$plot_objects$roc <- p; print(p) })
  
  output$ML101_eval_calib_model_selector_ui <- renderUI({
    if (is.null(rv$cv_results) || nrow(rv$cv_results) == 0) { p("No models.") } else { selectInput("ML101_eval_selected_calib_model", "Select Model", choices = rv$cv_results$model) }
  })
  
  calibration_plot_object <- reactive({
    req(input$ML101_eval_selected_calib_model, rv$cv_predictions, input$ML101_eval_cv_folds)
    pred_data <- rv$cv_predictions %>% filter(model == input$ML101_eval_selected_calib_model) %>% pull(predictions) %>% bind_rows()
    p <- ggplot(pred_data, aes(x = pred, y = obs)) +
      geom_smooth(method = "loess", se = TRUE, color = "blue") + geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "red") + coord_cartesian(xlim = c(0, 1), ylim = c(0, 1)) +
      labs(title = paste("Calibration Curve:", input$ML101_eval_selected_calib_model), subtitle = paste0("Based on ", input$ML101_eval_cv_folds, "-folds"), x = "Prediction Probability", y = "Observed Frequency") + theme_minimal(base_size = 14)
    return(p)
  })
  
  output$ML101_eval_calib_plot_ui <- renderUI({ req(input$ML101_eval_selected_calib_model); plotOutput("ML101_eval_calibration_plot", height="500px") })
  output$ML101_eval_calibration_plot <- renderPlot({ p <- calibration_plot_object(); rv$plot_objects$calibration <- p; print(p) })
  
  create_download_handler_fixed <- function(plot_obj_reactive, filename_prefix) {
    downloadHandler(
      filename = function() {
        paste0(filename_prefix, "-", Sys.Date(), ".png")
      },
      content = function(file) {
        plot_to_save <- plot_obj_reactive()
        req(plot_to_save)
        ggsave(
          filename = file,
          plot = plot_to_save,
          device = "png",
          width = 10,
          height = 8,
          dpi = 300
        )
      }
    )
  }
  
  output$ML101_eval_download_forest_plot_btn <- create_download_handler_fixed(forest_plot_object, "cv_performance_forest_plot")
  output$ML101_eval_download_roc_plot_btn <- create_download_handler_fixed(roc_plot_object, "roc_curve_plot")
  output$ML101_eval_download_calib_plot_btn <- create_download_handler_fixed(calibration_plot_object, "calibration_curve_plot")
  
  # ============================================================================
  # --- Deployment (ML101_deploy_*) ---
  # ============================================================================
  
  output$ML101_deploy_final_model_selector_ui <- renderUI({
    if (is.null(rv$cv_results) || nrow(rv$cv_results) == 0) {
      p("No models available.")
    } else {
      selectInput("ML101_deploy_final_model_choice", "Select Model Based on CV", choices = rv$cv_results$model)
    }
  })
  
  observeEvent(input$ML101_deploy_finalize_model_btn, {
    req(input$ML101_deploy_final_model_choice, rv$processed_data, rv$target_var, input$ML101_deploy_shap_speed, input$ML101_eval_downsample_ratio)
    
    withProgress(message = 'Deploying...', value = 0.2, {
      tryCatch({
        chosen_model_name <- input$ML101_deploy_final_model_choice
        classVar <- rv$target_var
        
        ratio <- as.numeric(input$ML101_eval_downsample_ratio)
        train_data_full <- rv$processed_data
        
        if (!is.na(ratio) && ratio > 0) {
          pos_data <- train_data_full[train_data_full[[classVar]] == 1, ]
          neg_data <- train_data_full[train_data_full[[classVar]] == 0, ]
          
          if (nrow(pos_data) <= nrow(neg_data)) {
            minority_data <- pos_data
            majority_data <- neg_data
          } else {
            minority_data <- neg_data
            majority_data <- pos_data
          }
          
          target_majority_n <- min(nrow(majority_data), round(nrow(minority_data) * ratio))
          
          set.seed(999) 
          majority_downsampled <- majority_data[sample(nrow(majority_data), target_majority_n), ]
          
          train_data_full <- rbind(minority_data, majority_downsampled)
          train_data_full <- train_data_full[sample(nrow(train_data_full)), ]
        }
        
        Train_label <- train_data_full[, classVar, drop = FALSE]
        Train_set <- train_data_full[, setdiff(names(train_data_full), classVar), drop = FALSE]
        
        incProgress(0.2, detail = "Retraining...")
        method_parts <- strsplit(chosen_model_name, "\\+")[[1]]
        var_select_method <- if(length(method_parts) == 1) "simple" else method_parts[1]
        model_build_method <- if(length(method_parts) == 1) method_parts[1] else method_parts[2]
        
        if (var_select_method != "simple") {
          selected_vars <- RunML(method = var_select_method, Train_set = Train_set, Train_label = Train_label, mode = "Variable", classVar = classVar)
        } else {
          selected_vars <- colnames(Train_set)
        }
        
        current_train_set <- Train_set[, selected_vars, drop=FALSE]
        final_model_obj <- RunML(method = model_build_method, Train_set = current_train_set, Train_label = Train_label, mode = "Model", classVar = classVar)
        
        if(is.null(final_model_obj)){ stop(paste("Failed", chosen_model_name)) }
        
        rv$deployed_model_fit <- final_model_obj
        rv$deployed_model_name <- chosen_model_name
        
        pred_wrapper <- function(model, newdata) { CalPredictScore(fit = model, new_data = newdata) }
        
        X_explain <- rv$processed_data[, final_model_obj$subFeature, drop = FALSE]
        
        incProgress(0.1, detail = "Creating Explainer...")
        dalex_explainer <- DALEX::explain(model = final_model_obj, data = X_explain, y = rv$processed_data[[rv$target_var]], predict_function = pred_wrapper, label = chosen_model_name, type = "classification")
        rv$dalex_explainer <- dalex_explainer
        
        incProgress(0.2, detail = "Calculating SHAP...")
        
        set.seed(123)
        bg_size <- switch(input$ML101_deploy_shap_speed, "test" = 10, "fast" = 50, "medium" = 150, "accurate" = nrow(X_explain), 150)
        bg_size <- min(nrow(X_explain), bg_size)
        bg_X_sample <- X_explain[sample(nrow(X_explain), bg_size), ]
        
        showNotification(paste0("SHAP mode: '", input$ML101_deploy_shap_speed, "'. Takes a long time, please be patient."), type="message", duration = 8)
        
        shap_values <- suppressWarnings(kernelshap(object = final_model_obj, X = X_explain, pred_fun = pred_wrapper, bg_X = bg_X_sample))
        rv$shapviz_global <- shapviz(shap_values, X = X_explain)
        
        rv$data_to_download$shap_global_values <- as.data.frame(rv$shapviz_global$S) %>% mutate(sample_id = rownames(X_explain))
        rv$data_to_download$shap_global_importance <- as.data.frame(sv_importance(rv$shapviz_global, kind="bar")$data)
        
        incProgress(0.3, detail = "Done!")
        showNotification(paste("Model", chosen_model_name, "Deployed!"), type = "message", duration=8)
        updateTabItems(session, "tabs", "tab_explain")
        
      }, error = function(e){ showNotification(paste("Error:", e$message), type="error", duration=10) })
    })
  })
  
  output$ML101_deploy_status_ui <- renderUI({
    if (!is.null(rv$deployed_model_fit)) {
      valueBox(value = rv$deployed_model_name, subtitle = "Deployed Model", icon = icon("check-circle"), color = "green", width = 12)
    } else {
      valueBox(value = "None", subtitle = "Deployed Model", icon = icon("hourglass-start"), color = "yellow", width = 12)
    }
  })
  
  output$ML101_deploy_save_project_btn <- downloadHandler(
    filename = function() { req(rv$deployed_model_name); paste0("full_project-", rv$deployed_model_name, "-", Sys.Date(), ".rds") },
    content = function(file) {
      req(rv$deployed_model_fit, rv$raw_data, rv$cv_results)
      project_to_save <- list(
        model_fit = rv$deployed_model_fit, model_name = rv$deployed_model_name,
        recipe = rv$recipe, target_var = rv$target_var, raw_data = rv$raw_data,
        cv_results = rv$cv_results, cv_predictions = rv$cv_predictions,
        shapviz_global = rv$shapviz_global, dalex_explainer = rv$dalex_explainer,
        timestamp = Sys.time()
      )
      saveRDS(project_to_save, file)
      showNotification("Project Saved!", type="message")
    }
  )
  
  output$ML101_deploy_download_final_model <- downloadHandler(
    filename = function() { req(rv$deployed_model_name); paste0("deployed_model-", rv$deployed_model_name, "-", Sys.Date(), ".rds") },
    content = function(file) { req(rv$deployed_model_fit); saveRDS(rv$deployed_model_fit, file) }
  )
  
  output$ML101_deploy_download_prediction_app <- downloadHandler(
    filename = function() {
      req(rv$deployed_model_name)
      paste0("Shiny_Calculator_with_SHAP-", rv$deployed_model_name, "-", Sys.Date(), ".zip")
    },
    content = function(file) {
      req(rv$deployed_model_fit, rv$recipe, rv$raw_data, rv$processed_data)
      
      temp_dir <- tempdir()
      app_dir <- file.path(temp_dir, "ShinyCalculator_SHAP")
      if (dir.exists(app_dir)) unlink(app_dir, recursive = TRUE)
      dir.create(app_dir)
      
      saveRDS(rv$deployed_model_fit, file.path(app_dir, "model.rds"))
      saveRDS(rv$recipe, file.path(app_dir, "recipe.rds"))
      
      X_full <- rv$processed_data[, rv$deployed_model_fit$subFeature, drop = FALSE]
      set.seed(123)
      bg_size <- min(nrow(X_full), 100)
      background_data <- X_full[sample(nrow(X_full), bg_size), ]
      saveRDS(background_data, file.path(app_dir, "background_data.rds"))
      
      raw_features_for_ui <- rv$recipe$var_info$variable[rv$recipe$var_info$role == 'predictor']
      raw_data_for_ui <- rv$raw_data[, raw_features_for_ui, drop = FALSE]
      saveRDS(raw_data_for_ui, file.path(app_dir, "raw_data_for_ui.rds"))
      
      model_class <- class(rv$deployed_model_fit)[1]
      model_pkg <- switch(model_class,
                          "plsRglmmodel" = "plsRglm",
                          "lognet" = "glmnet",
                          "rfsrc" = "randomForestSRC",
                          "xgb.Booster" = "xgboost",
                          model_class 
      )
      required_pkgs <- c("shiny", "shinydashboard", "dplyr", "recipes", "kernelshap", "shapviz", "ggplot2", model_pkg)
      required_pkgs <- unique(required_pkgs)
      libs_str <- paste0('library(', required_pkgs, ')', collapse = "\n")
      
      ui_inputs_list <- lapply(names(raw_data_for_ui), function(var_name) {
        col_data <- raw_data_for_ui[[var_name]]
        if (is.factor(col_data) || is.character(col_data)) {
          choices <- deparse(unique(na.omit(as.character(col_data))))
          sprintf('selectInput(inputId = "%s", label = "%s", choices = %s)', var_name, var_name, choices)
        } else {
          default_val <- median(col_data, na.rm = TRUE)
          final_val <- if (is.numeric(default_val) && !is.na(default_val)) round(default_val, 2) else 0
          sprintf('numericInput(inputId = "%s", label = "%s", value = %s)', var_name, var_name, final_val)
        }
      })
      ui_inputs_str <- paste(ui_inputs_list, collapse = ",\n")
      
      app_content <- glue::glue('
# ===================================================================
#  Standalone ML Inference App with SHAP
# ===================================================================

library({paste(required_pkgs, collapse=")\nlibrary(")})

model_fit <- readRDS("model.rds")
recipe <- readRDS("recipe.rds")
raw_data_for_ui <- readRDS("raw_data_for_ui.rds")
background_data <- readRDS("background_data.rds")

CalPredictScore <- function(fit, new_data){{
  if(!"subFeature" %in% names(fit)) {{
    stop("Model object does not have a \'subFeature\' element.")
  }}
  new_data <- new_data[, fit$subFeature, drop = FALSE]
  RS <- suppressMessages(suppressWarnings(switch(
    EXPR = class(fit)[1],
    "lognet"         = predict(fit, type = "response", newx = as.matrix(new_data)),
    "glm"            = predict(fit, type = "response", newdata = as.data.frame(new_data)),
    "svm.formula"    = attr(predict(fit, as.data.frame(new_data), probability = T), "probabilities")[, "1"],
    "svm"            = attr(predict(fit, as.data.frame(new_data), probability = T), "probabilities")[, "1"],
    "train"          = predict(fit, new_data, type = "prob")[[2]],
    "glmboost"       = predict(fit, type = "response", newdata = as.data.frame(new_data)),
    "plsRglmmodel"   = predict(fit, type = "response", newdata = as.data.frame(new_data)),
    "rfsrc"          = predict(fit, as.data.frame(new_data))$predicted[, "1"],
    "gbm"            = predict(fit, type = "response", newdata = as.data.frame(new_data), n.trees = fit$n.trees),
    "xgb.Booster"    = predict(fit, as.matrix(new_data)),
    "naiveBayes"     = predict(object = fit, type = "raw", newdata = new_data)[, "1"]
  )))
  RS = as.numeric(as.vector(RS))
  names(RS) = rownames(new_data)
  return(RS)
}}

ui <- dashboardPage(
  dashboardHeader(title = "Risk Prediction & SHAP Explanation"),
  dashboardSidebar(disable = TRUE),
  dashboardBody(
    fluidRow(
      box(
        title = "Input Instance Features", status = "primary", solidHeader = TRUE, width = 5,
        {ui_inputs_str},
        hr(),
        actionButton("predict_btn", "Generate Prediction & SHAP", icon = icon("magic"), class = "btn-success btn-lg btn-block")
      ),
      box(
        title = "Prediction & Explanation", status = "success", solidHeader = TRUE, width = 7,
        h4("Predicted Probability"),
        valueBoxOutput("prediction_result_box", width = 12),
        hr(),
        tabsetPanel(
          id = "shap_tabs",
          tabPanel("Waterfall", 
                   h5("This plot shows how each feature pushes the baseline prediction to the final model output."),
                   plotOutput("shap_waterfall_plot", height = "500px")
          ),
          tabPanel("Force Plot", 
                   h5("This plot shows the competing forces of features increasing (red) and decreasing (blue) the risk."),
                   plotOutput("shap_force_plot", height = "300px")
          )
        )
      )
    )
  )
)

server <- function(input, output, session) {{
  results <- eventReactive(input$predict_btn, {{
    withProgress(message = "Calculating SHAP...", value = 0.5, {{
      tryCatch({{
        new_instance_list <- lapply(names(raw_data_for_ui), function(var) {{ input[[var]] }})
        names(new_instance_list) <- names(raw_data_for_ui)
        new_instance_raw_df <- as.data.frame(new_instance_list, stringsAsFactors = FALSE)
        
        for(var in names(raw_data_for_ui)) {{
          original_col <- raw_data_for_ui[[var]]
          if (is.factor(original_col)) {{ new_instance_raw_df[[var]] <- factor(new_instance_raw_df[[var]], levels = levels(original_col)) }}
          else if (is.integer(original_col)) {{ new_instance_raw_df[[var]] <- as.integer(new_instance_raw_df[[var]]) }}
          else if (is.numeric(original_col)) {{ new_instance_raw_df[[var]] <- as.numeric(new_instance_raw_df[[var]]) }}
        }}
        
        target_var_from_recipe <- recipe$var_info$variable[recipe$var_info$role == "outcome"][1]
        new_instance_raw_df[[target_var_from_recipe]] <- NA
        new_instance_processed_df <- bake(recipe, new_data = new_instance_raw_df)
        
        score <- CalPredictScore(fit = model_fit, new_data = new_instance_processed_df)
        
        pred_wrapper <- function(model, newdata) {{ CalPredictScore(fit = model, new_data = newdata) }}
        X_for_shap <- new_instance_processed_df[, model_fit$subFeature, drop = FALSE]
        shap_values_ind <- suppressWarnings(kernelshap(
            object = model_fit, X = X_for_shap, pred_fun = pred_wrapper, bg_X = background_data
        ))
        shap_viz_object <- shapviz(shap_values_ind)
        
        waterfall_plot <- sv_waterfall(shap_viz_object) + theme_minimal(base_size = 14)
        force_plot <- sv_force(shap_viz_object, max_display = 12) + theme_minimal(base_size = 14)
        
        return(list(score = score, waterfall_plot = waterfall_plot, force_plot = force_plot, error = NULL))
      }}, error = function(e) {{
        return(list(score = NULL, waterfall_plot = NULL, force_plot = NULL, error = paste("Error:", e$message)))
      }})
    }})
  }})
  
  output$prediction_result_box <- renderValueBox({{
    res <- results()
    if (is.null(res$error)) {{
      valueBox(value = format(round(res$score, 4), nsmall = 4), subtitle = "Predicted Probability", icon = icon("heart-pulse"), color = "aqua")
    }} else {{
      valueBox(value = "Error", subtitle = res$error, icon = icon("exclamation-triangle"), color = "red")
    }}
  }})
  
  output$shap_waterfall_plot <- renderPlot({{
    res <- results()
    if (is.null(res$error)) {{ res$waterfall_plot }} else {{ ggplot() + theme_void() + labs(title = "Failed", subtitle = res$error) }}
  }})
  
  output$shap_force_plot <- renderPlot({{
    res <- results()
    if (is.null(res$error)) {{ res$force_plot }} else {{ ggplot() + theme_void() + labs(title = "Failed", subtitle = res$error) }}
  }})
}}
shinyApp(ui, server)
')
  
  writeLines(app_content, file.path(app_dir, "app.R"))
  
  readme_content <- "
How to Run this ML App:

1. Ensure R and RStudio are installed.
2. Unzip this file.
3. Open RStudio.
4. Click File -> Open File... and open `app.R`.
5. If prompted to install packages, click 'Yes' or 'Install'.
6. Click 'Run App' in the top right of the editor.
"
  writeLines(readme_content, file.path(app_dir, "README.txt"))
  
  owd <- getwd(); on.exit(setwd(owd)); setwd(temp_dir)
  zip::zip(zipfile = file, files = "ShinyCalculator_SHAP")
  
    }, contentType = "application/zip"
  )

# ============================================================================
# --- Explainability (ML101_explain_*) ---
# ============================================================================

output$ML101_explain_prediction_form_ui <- renderUI({
  req(rv$recipe, rv$raw_data)
  raw_features <- rv$recipe$var_info$variable[rv$recipe$var_info$role == 'predictor']
  
  lapply(raw_features, function(var) {
    col_data <- rv$raw_data[[var]]
    if (is.factor(col_data) || is.character(col_data)) {
      choices <- unique(na.omit(as.character(col_data)))
      selectInput(inputId = paste0("ML101_explain_pred_var_", var), label = var, choices = choices)
    } else {
      default_val <- median(col_data, na.rm = TRUE)
      final_val <- if (is.numeric(default_val) && !is.na(default_val)) round(default_val, 2) else 0
      numericInput(inputId = paste0("ML101_explain_pred_var_", var), label = var, value = final_val)
    }
  })
})

observeEvent(input$ML101_explain_fill_sample, {
  req(rv$raw_data, rv$recipe)
  sample_row <- sample_n(rv$raw_data, 1)
  raw_features <- rv$recipe$var_info$variable[rv$recipe$var_info$role == 'predictor']
  lapply(raw_features, function(var) {
    value_to_set <- sample_row[[var]]
    if (is.factor(rv$raw_data[[var]]) || is.character(rv$raw_data[[var]])) {
      updateSelectInput(session, paste0("ML101_explain_pred_var_", var), selected = as.character(value_to_set))
    } else {
      updateNumericInput(session, paste0("ML101_explain_pred_var_", var), value = value_to_set)
    }
  })
  showNotification("Random sample loaded.", type = "message")
})

observeEvent(input$ML101_explain_run_btn, {
  req(rv$deployed_model_fit, rv$recipe)
  rv$shapviz_individual <- NULL; rv$prediction_score <- NULL; rv$prediction_error <- NULL
  
  withProgress(message = 'Generating Explanation', value = 0.5, {
    tryCatch({
      raw_features <- rv$recipe$var_info$variable[rv$recipe$var_info$role == 'predictor']
      new_instance_list <- lapply(raw_features, function(var) { input[[paste0("ML101_explain_pred_var_", var)]] })
      names(new_instance_list) <- raw_features
      new_instance_raw_df <- as.data.frame(new_instance_list, stringsAsFactors = FALSE)
      
      for(var in raw_features) {
        original_col <- rv$raw_data[[var]]
        if (is.factor(original_col)) { new_instance_raw_df[[var]] <- factor(new_instance_raw_df[[var]], levels = levels(original_col))
        } else if (is.integer(original_col)) { new_instance_raw_df[[var]] <- as.integer(new_instance_raw_df[[var]])
        } else if (is.numeric(original_col)) { new_instance_raw_df[[var]] <- as.numeric(new_instance_raw_df[[var]]) }
      }
      
      target_var_from_recipe <- rv$recipe$var_info$variable[rv$recipe$var_info$role == 'outcome'][1]
      new_instance_raw_df[[target_var_from_recipe]] <- NA
      
      new_instance_processed_df <- bake(rv$recipe, new_data = new_instance_raw_df)
      
      rv$prediction_score <- CalPredictScore(fit = rv$deployed_model_fit, new_data = new_instance_processed_df)
      
      set.seed(123)
      X_explain_full <- rv$processed_data[, rv$deployed_model_fit$subFeature, drop = FALSE]
      bg_size_ind <- min(nrow(X_explain_full), 100)
      bg_X_sample <- X_explain_full[sample(nrow(X_explain_full), bg_size_ind), ]
      
      X_for_shap <- new_instance_processed_df[, rv$deployed_model_fit$subFeature, drop = FALSE]
      if (!is.data.frame(X_for_shap) && !is.matrix(X_for_shap) || !all(dim(X_for_shap) >= 1)) {
        stop("Invalid dimension for X_for_shap.")
      }
      
      pred_wrapper <- function(model, newdata) {
        safe_fallback_value <- mean(CalPredictScore(fit = model, new_data = bg_X_sample), na.rm = TRUE)
        predictions <- tryCatch({
          CalPredictScore(fit = model, new_data = newdata)
        }, error = function(e) { rep(NA_real_, nrow(newdata)) })
        predictions[is.na(predictions) | !is.finite(predictions)] <- safe_fallback_value
        return(predictions)
      }
      
      shap_values_ind <- suppressWarnings(kernelshap(object = rv$deployed_model_fit, X = X_for_shap, pred_fun = pred_wrapper, bg_X = bg_X_sample))
      
      if (any(is.na(shap_values_ind$S))) {
        showNotification("Warning: Numerical instability.", type = "warning")
        shap_values_ind$S[is.na(shap_values_ind$S)] <- 0
      }
      
      rv$shapviz_individual <- shapviz(shap_values_ind)
      
      incProgress(0.5, 'Done!')
    }, error = function(e){
      rv$prediction_error <- e$message
      showNotification(paste("Error:", e$message), type="error", duration=10)
    })
  })
})

output$ML101_explain_prediction_result_ui <- renderUI({
  if (!is.null(rv$prediction_error)) {
    valueBox("Error", "Cannot Generate", icon = icon("exclamation-triangle"), color = "red", width = 12)
  } else if (!is.null(rv$prediction_score)) {
    valueBox(format(round(rv$prediction_score, 4), nsmall = 4), "Predicted Probability", icon = icon("heart-pulse"), color = "aqua", width = 12)
  } else {
    valueBox("N/A", "Click Generate", icon = icon("question-circle"), color = "light-blue", width = 12)
  }
})

output$ML101_explain_interpretation_ui <- renderUI({
  req(rv$prediction_score)
  score <- rv$prediction_score
  interpretation_text <- if (score >= 0.75) "Highly likely (P ≥ 0.75)" else if (score >= 0.5) "Likely (0.5 ≤ P < 0.75)" else if (score >= 0.25) "Unlikely (0.25 ≤ P < 0.5)" else "Highly unlikely (P < 0.25)"
  tags$p(strong(interpretation_text), style = "font-size: 16px; text-align: center; margin-top: 10px; color: #333333;")
})

output$ML101_explain_waterfall_plot_ui <- renderUI({ req(rv$shapviz_individual); plotOutput("ML101_explain_waterfall_plot") })
output$ML101_explain_waterfall_plot <- renderPlot({ req(rv$shapviz_individual); sv_waterfall(rv$shapviz_individual) + labs(title = "SHAP Waterfall Plot") + theme_minimal(base_size = 14) })

output$ML101_explain_force_plot_ui <- renderUI({ req(rv$shapviz_individual); plotOutput("ML101_explain_force_plot") })
output$ML101_explain_force_plot <- renderPlot({ req(rv$shapviz_individual); sv_force(rv$shapviz_individual) + labs(title = "SHAP Force Plot") + theme_minimal(base_size = 14) })

output$ML101_explain_beeswarm_plot_ui <- renderUI({ req(rv$shapviz_global); plotOutput("ML101_explain_beeswarm_plot", height = "600px") })
output$ML101_explain_beeswarm_plot <- renderPlot({ req(rv$shapviz_global); sv_importance(rv$shapviz_global, kind = "beeswarm") + theme_bw(base_size = 14) })

output$ML101_explain_barplot_ui <- renderUI({ req(rv$shapviz_global); plotOutput("ML101_explain_barplot", height = "600px") })
output$ML101_explain_barplot <- renderPlot({ req(rv$shapviz_global); sv_importance(rv$shapviz_global, kind = "bar", show_numbers = TRUE) + theme_bw(base_size = 14) })

output$ML101_explain_download_shap_values <- downloadHandler(
  filename = function() { "global_shap_values.csv" },
  content = function(file) { req(rv$data_to_download$shap_global_values); write.csv(rv$data_to_download$shap_global_values, file, row.names = FALSE) }
)
output$ML101_explain_download_shap_importance <- downloadHandler(
  filename = function() { "global_shap_feature_importance.csv" },
  content = function(file) { req(rv$data_to_download$shap_global_importance); write.csv(rv$data_to_download$shap_global_importance, file, row.names = FALSE) }
)

output$ML101_explain_dependence_selector_ui <- renderUI({ req(rv$shapviz_global); selectInput("ML101_explain_dependence_var", "Select Feature", choices = colnames(rv$shapviz_global$X)) })
output$ML101_explain_dependence_plot_ui <- renderUI({ req(input$ML101_explain_dependence_var); plotOutput("ML101_explain_dependence_plot", height = "500px") })
output$ML101_explain_dependence_plot <- renderPlot({ req(rv$shapviz_global, input$ML101_explain_dependence_var); sv_dependence(rv$shapviz_global, v = input$ML101_explain_dependence_var, color_var = "auto") + theme_bw(base_size = 14) })

output$ML101_explain_interaction_vars_selector_ui <- renderUI({
  req(rv$dalex_explainer)
  model_data <- rv$processed_data[, rv$deployed_model_fit$subFeature, drop = FALSE]
  numeric_features <- names(model_data)[sapply(model_data, is.numeric)]
  if (length(numeric_features) < 2) { return(p("Need at least 2 numeric features.")) }
  fluidRow(
    column(6, selectInput("ML101_explain_interact_var1", "Variable 1", choices = numeric_features)),
    column(6, selectInput("ML101_explain_interact_var2", "Variable 2", choices = numeric_features, selected = if(length(numeric_features)>1) numeric_features[[2]] else NULL))
  )
})

output$ML101_explain_interaction_plot_ui <- renderUI({ req(input$ML101_explain_interact_var1, input$ML101_explain_interact_var2); plotOutput("ML101_explain_interaction_plot", height = "500px") })
output$ML101_explain_interaction_plot <- renderPlot({
  req(rv$dalex_explainer, input$ML101_explain_interact_var1, input$ML101_explain_interact_var2)
  if(input$ML101_explain_interact_var1 == input$ML101_explain_interact_var2) { return(ggplot() + theme_void() + labs(title = "Select diff vars")) }
  tryCatch({
    set.seed(123)
    profile <- DALEX::model_profile(explainer = rv$dalex_explainer, variables = c(input$ML101_explain_interact_var1, input$ML101_explain_interact_var2))
    plot(profile, geom = "profiles") + labs(title = paste("Interaction:", input$ML101_explain_interact_var1, "&", input$ML101_explain_interact_var2)) + theme_minimal(base_size = 14)
  }, error = function(e) { ggplot() + theme_void() + labs(title = "Failed", subtitle = e$message) })
})

output$ML101_explain_heatmap_ui <- renderUI({ req(rv$deployed_model_fit); plotOutput("ML101_explain_sample_complex_heatmap", height = "800px") })
output$ML101_explain_sample_complex_heatmap <- renderPlot({
  req(rv$processed_data, rv$deployed_model_fit, rv$target_var)
  tryCatch({
    data_mat <- rv$processed_data[, rv$deployed_model_fit$subFeature]
    predictions <- CalPredictScore(rv$deployed_model_fit, rv$processed_data)
    outcomes <- rv$processed_data[[rv$target_var]]
    zero_var_cols <- which(apply(data_mat, 2, var, na.rm = TRUE) == 0)
    if (length(zero_var_cols) > 0) { data_mat <- data_mat[, -zero_var_cols] }
    if (ncol(data_mat) == 0) { stop("All vars have 0 variance.") }
    col_order <- order(predictions)
    ha <- ComplexHeatmap::HeatmapAnnotation(`Prediction Probability` = ComplexHeatmap::anno_barplot(predictions[col_order], gp = gpar(fill = "lightblue"), height = unit(2, "cm")), `True Outcome` = outcomes[col_order], col = list(`True Outcome` = c("0" = "green", "1" = "red")))
    scaled_mat <- t(scale(data_mat))
    ComplexHeatmap::Heatmap(scaled_mat[, col_order], name = "Z-score", cluster_columns = FALSE, cluster_rows = TRUE, show_column_names = FALSE, column_title = "Overall Feature Heatmap (Ascending order)", bottom_annotation = ha, row_names_gp = gpar(fontsize = 8))
  }, error = function(e) { plot(NULL, xlim=c(0,1), ylim=c(0,1), ann=FALSE, axes=FALSE); text(0.5, 0.5, paste("Failed:\n", e$message), cex=1.2, col="red") })
})

# ============================================================================
# --- Validation (ML101_val_*) ---
# ============================================================================

observeEvent(input$ML101_val_load_project_file, {
  req(input$ML101_val_load_project_file)
  tryCatch({
    loaded_object <- readRDS(input$ML101_val_load_project_file$datapath)
    req_names <- c("model_fit", "recipe", "target_var")
    if (!is.list(loaded_object) || !all(req_names %in% names(loaded_object))) { stop("Not valid project.") }
    rv$val_project_data <- loaded_object
    showNotification("Project loaded!", type = "message")
  }, error = function(e) { showNotification(paste("Error:", e$message), type = "error"); rv$val_project_data <- NULL })
})

observeEvent(input$ML101_val_upload_data, {
  req(input$ML101_val_upload_data)
  file_path <- input$ML101_val_upload_data$datapath
  file_ext <- tools::file_ext(input$ML101_val_upload_data$name)
  data <- tryCatch({
    switch(file_ext, csv = vroom(file_path, delim = ","), xls = read_excel(file_path), xlsx = read_excel(file_path), stop("Unsupported."))
  }, error = function(e) { showNotification(paste("Error:", e$message), type = "error"); return(NULL) })
  if (!is.null(data)) { rv$val_raw_data <- data %>% janitor::clean_names(); showNotification("Data uploaded.", type = "message") }
})

observeEvent(input$ML101_val_start_btn, {
  req(rv$val_project_data, rv$val_raw_data)
  withProgress(message = 'Running Validation', value = 0, {
    tryCatch({
      incProgress(0.1, detail = "Prep...")
      model_fit <- rv$val_project_data$model_fit; recipe <- rv$val_project_data$recipe; target_var <- rv$val_project_data$target_var
      val_data <- rv$val_raw_data
      if (!target_var %in% names(val_data)) { stop(paste("Target not found:", target_var)) }
      
      target_vals <- val_data[[target_var]]
      unique_vals <- unique(na.omit(target_vals))
      if (length(unique_vals) == 2) {
        sorted_vals <- sort(unique_vals); positive_class <- sorted_vals[2]
        val_data[[target_var]] <- ifelse(val_data[[target_var]] == positive_class, 1, 0)
      } else { stop("Target is not binary.") }
      
      incProgress(0.2, detail = "Preprocessing...")
      processed_val_data <- bake(recipe, new_data = val_data)
      
      incProgress(0.3, detail = "Predicting...")
      pred_scores <- CalPredictScore(fit = model_fit, new_data = processed_val_data)
      
      results_df <- data.frame(truth = as.factor(processed_val_data[[target_var]]), prob = pred_scores)
      levels(results_df$truth) <- c("0", "1")
      
      incProgress(0.1, detail = "AUC...")
      roc_obj <- pROC::roc(response = results_df$truth, predictor = results_df$prob, levels = c("0", "1"), quiet = TRUE, ci = TRUE)
      
      incProgress(0.1, detail = "PR...")
      pr_curve_data <- yardstick::pr_curve(results_df, truth, prob, event_level = "second")
      pr_auc_val <- yardstick::pr_auc(results_df, truth, prob, event_level = "second")$.estimate
      
      rv$val_results <- list(roc_obj = roc_obj, pr_curve_data = pr_curve_data, pr_auc = pr_auc_val, results_df = results_df, target_var = target_var, model_name = rv$val_project_data$model_name)
      rv$data_to_download$validation_predictions <- results_df
      
      incProgress(0.1, detail = "Done!")
      showNotification("Complete!", type = "message")
      updateTabItems(session, "tabs", "tab_comparison")
      
    }, error = function(e) { showNotification(paste("Error:", e$message), type = "error"); rv$val_results <- NULL })
  })
})

output$ML101_val_roc_plot_ui <- renderUI({ req(rv$val_results); plotOutput("ML101_val_roc_plot", height="500px") })
output$ML101_val_roc_plot <- renderPlot({ req(rv$val_results); roc_obj <- rv$val_results$roc_obj; ggroc(roc_obj) + theme_minimal(base_size = 14) + labs(title = "External Validation Set ROC Curve", subtitle = paste0("AUC = ", round(roc_obj$auc, 3))) + geom_segment(aes(x = 1, xend = 0, y = 0, yend = 1), color="grey", linetype="dashed") })
output$ML101_val_roc_metrics <- renderPrint({ req(rv$val_results); cat(paste0("AUC: ", round(rv$val_results$roc_obj$auc, 4), "\n95% CI: ", round(rv$val_results$roc_obj$ci[1], 4), " - ", round(rv$val_results$roc_obj$ci[3], 4))) })

output$ML101_val_pr_plot_ui <- renderUI({ req(rv$val_results); plotOutput("ML101_val_pr_plot", height="500px") })
output$ML101_val_pr_plot <- renderPlot({ req(rv$val_results); autoplot(rv$val_results$pr_curve_data) + labs(title = "External Validation Set PR Curve") + theme_minimal(base_size = 14) })
output$ML101_val_pr_auc <- renderText({ req(rv$val_results); paste("PR-AUC:", round(rv$val_results$pr_auc, 4)) })

output$ML101_val_calib_plot_ui <- renderUI({ req(rv$val_results); plotOutput("ML101_val_calib_plot", height="500px") })
output$ML101_val_calib_plot <- renderPlot({ req(rv$val_results); ggplot(rv$val_results$results_df, aes(x = prob, y = as.numeric(as.character(truth)))) + geom_smooth(method = "loess", se = TRUE, color = "blue") + geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "red") + coord_cartesian(xlim = c(0, 1), ylim = c(0, 1)) + labs(title = "External Validation Set Calibration Curve", x = "Prediction Probability", y = "Observed Frequency") + theme_minimal(base_size = 14) })

output$ML101_val_score_dist_plot_ui <- renderUI({ req(rv$val_results); plotOutput("ML101_val_score_dist_plot", height="500px") })
output$ML101_val_score_dist_plot <- renderPlot({ req(rv$val_results); ggplot(rv$val_results$results_df, aes(x = prob, fill = truth)) + geom_density(alpha = 0.7) + scale_fill_brewer(palette = "Set1", labels = c("Negative", "Positive")) + labs(title = "Score Distribution Plot", x = "Prediction Probability", y = "Density", fill = "True Class") + theme_minimal(base_size = 14) })

output$ML101_val_download_predictions <- downloadHandler(
  filename = function() { "external_validation_predictions.csv" },
  content = function(file) { req(rv$data_to_download$validation_predictions); write.csv(rv$data_to_download$validation_predictions, file, row.names = FALSE) }
)

# ============================================================================
# --- Comparison (ML101_comp_*) ---
# ============================================================================

load_model_for_comparison <- function(file_input, model_num) {
  req(file_input)
  tryCatch({
    loaded_object <- readRDS(file_input$datapath)
    req_names <- c("model_name", "cv_results", "shapviz_global", "raw_data", "recipe", "target_var", "model_fit")
    if (!is.list(loaded_object) || !all(req_names %in% names(loaded_object))) { stop(paste0("Model ", model_num, " file invalid.")) }
    if (model_num == 1) rv$comp_model1_data <- loaded_object
    if (model_num == 2) rv$comp_model2_data <- loaded_object
    showNotification(paste("Model", model_num, "loaded!"), type = "message")
  }, error = function(e) { showNotification(paste("Error:", e$message), type = "error") })
}

observeEvent(input$ML101_comp_load_model1, { load_model_for_comparison(input$ML101_comp_load_model1, 1) })
observeEvent(input$ML101_comp_load_model2, { load_model_for_comparison(input$ML101_comp_load_model2, 2) })

observeEvent(input$ML101_comp_start_btn, {
  req(rv$comp_model1_data, rv$comp_model2_data)
  withProgress(message = "Preparing...", value = 0.2, {
    tryCatch({
      m1_res <- rv$comp_model1_data$cv_results %>% filter(model == rv$comp_model1_data$model_name) %>% select(model, auc_mean, brier_mean, f1_mean)
      m2_res <- rv$comp_model2_data$cv_results %>% filter(model == rv$comp_model2_data$model_name) %>% select(model, auc_mean, brier_mean, f1_mean)
      comp_df <- bind_rows(m1_res, m2_res); names(comp_df) <- c("Model Ensemble", "Mean AUC", "Mean Brier Score", "Mean F1 Score")
      rv$comp_metrics <- comp_df
      
      incProgress(0.3, detail = "Stats...")
      common_data_raw <- rv$comp_model1_data$raw_data; target_var <- rv$comp_model1_data$target_var
      if (!target_var %in% names(common_data_raw)) { showNotification("Target not found.", type = "error"); return() }
      truth_vals <- common_data_raw[[target_var]]; unique_vals <- unique(na.omit(truth_vals))
      sorted_vals <- sort(unique_vals); positive_class <- sorted_vals[2]; truth_binary <- ifelse(truth_vals == positive_class, 1, 0)
      
      processed_data1 <- bake(rv$comp_model1_data$recipe, new_data = common_data_raw)
      pred1 <- CalPredictScore(rv$comp_model1_data$model_fit, processed_data1)
      processed_data2 <- bake(rv$comp_model2_data$recipe, new_data = common_data_raw)
      pred2 <- CalPredictScore(rv$comp_model2_data$model_fit, processed_data2)
      
      roc1 <- pROC::roc(truth_binary, pred1, quiet = TRUE); roc2 <- pROC::roc(truth_binary, pred2, quiet = TRUE)
      delong_test <- pROC::roc.test(roc1, roc2, method = "delong")
      
      nri_idi_res <- nricens::nricens(event = truth_binary, p.std = pred1, p.new = pred2, cut = c(0.2, 0.4), niter = 100, time = NULL)
      stats_df <- data.frame(Metric = c("DeLong Test p-value", "Net Reclassification Improvement", "Integrated Discrimination Improvement"), Value = c(scales::pvalue(delong_test$p.value), sprintf("%.3f (p = %s)", nri_idi_res$nri[1], scales::pvalue(nri_idi_res$nri[3])), sprintf("%.3f (p = %s)", nri_idi_res$idi[1], scales::pvalue(nri_idi_res$idi[3]))))
      rv$comp_stats <- stats_df
      
      rv$data_to_download$comparison_metrics <- comp_df
      rv$data_to_download$comparison_stats <- stats_df
      
      incProgress(0.5, detail = "Done!")
      showNotification("Success.", type = "message")
    }, error = function(e) { showNotification(paste("Error:", e$message), type = "error"); rv$comp_stats <- NULL })
  })
})

output$ML101_comp_metrics_table <- renderDT({ req(rv$comp_metrics); datatable(rv$comp_metrics, rownames = FALSE, options = list(dom = 't')) %>% formatRound(columns = 2:4, digits = 4) })
output$ML101_comp_stats_table <- gt::render_gt({ req(rv$comp_stats); gt::gt(rv$comp_stats) %>% gt::tab_header(title = "Model Comparison Statistical Tests") })
output$ML101_comp_download_metrics <- downloadHandler(filename = function() "model_comparison_metrics.csv", content = function(file) { req(rv$data_to_download$comparison_metrics); write.csv(rv$data_to_download$comparison_metrics, file, row.names = FALSE) })
output$ML101_comp_download_stats <- downloadHandler(filename = function() "model_comparison_stats.csv", content = function(file) { req(rv$data_to_download$comparison_stats); write.csv(rv$data_to_download$comparison_stats, file, row.names = FALSE) })

output$ML101_comp_imp_plot1_ui <- renderUI({ req(rv$comp_model1_data); plotOutput("ML101_comp_imp_plot1", height="600px") })
output$ML101_comp_imp_plot1 <- renderPlot({ req(rv$comp_model1_data); sv_importance(rv$comp_model1_data$shapviz_global, kind = "bar", show_numbers = TRUE) + labs(title = paste("Model 1:", rv$comp_model1_data$model_name)) + theme_bw(base_size = 14) })
output$ML101_comp_imp_plot2_ui <- renderUI({ req(rv$comp_model2_data); plotOutput("ML101_comp_imp_plot2", height="600px") })
output$ML101_comp_imp_plot2 <- renderPlot({ req(rv$comp_model2_data); sv_importance(rv$comp_model2_data$shapviz_global, kind = "bar", show_numbers = TRUE) + labs(title = paste("Model 2:", rv$comp_model2_data$model_name)) + theme_bw(base_size = 14) })

output$ML101_comp_dep_selector_ui <- renderUI({
  req(rv$comp_model1_data, rv$comp_model2_data)
  vars1 <- colnames(rv$comp_model1_data$shapviz_global$X); vars2 <- colnames(rv$comp_model2_data$shapviz_global$X)
  common_vars <- intersect(vars1, vars2)
  if (length(common_vars) == 0) { return(p("No shared feature can Comparison.")) }
  selectInput("ML101_comp_dep_var", "Select Shared Feature", choices = common_vars)
})

output$ML101_comp_dep_plot1_ui <- renderUI({ req(input$ML101_comp_dep_var); plotOutput("ML101_comp_dep_plot1", height="500px") })
output$ML101_comp_dep_plot1 <- renderPlot({ req(rv$comp_model1_data, input$ML101_comp_dep_var); if (!input$ML101_comp_dep_var %in% colnames(rv$comp_model1_data$shapviz_global$X)) return(NULL); sv_dependence(rv$comp_model1_data$shapviz_global, v = input$ML101_comp_dep_var, color_var = "auto") + labs(title = paste("Model 1 Dependence:", input$ML101_comp_dep_var)) + theme_bw(base_size = 14) })
output$ML101_comp_dep_plot2_ui <- renderUI({ req(input$ML101_comp_dep_var); plotOutput("ML101_comp_dep_plot2", height="500px") })
output$ML101_comp_dep_plot2 <- renderPlot({ req(rv$comp_model2_data, input$ML101_comp_dep_var); if (!input$ML101_comp_dep_var %in% colnames(rv$comp_model2_data$shapviz_global$X)) return(NULL); sv_dependence(rv$comp_model2_data$shapviz_global, v = input$ML101_comp_dep_var, color_var = "auto") + labs(title = paste("Model 2 Dependence:", input$ML101_comp_dep_var)) + theme_bw(base_size = 14) })

# ============================================================================
# V. Comprehensive Project Archive Export
# ============================================================================
output$ML101_global_download_plots <- downloadHandler(
  filename = function() {
    paste0("ML_Full_Project_Archive_", format(Sys.Date(), "%Y%m%d"), ".zip")
  },
  content = function(file) {
    req(rv)
    showNotification("Compiling project archive. Please wait...", type = "message", duration = 8)
    
    temp_dir <- tempdir()
    export_dir <- file.path(temp_dir, "ML_Project_Export")
    if(dir.exists(export_dir)) unlink(export_dir, recursive = TRUE)
    dir.create(export_dir)
    
    # --- 1. Export Data Matrices & Statistical Metrics ---
    if (!is.null(rv$raw_data)) write.csv(rv$raw_data, file.path(export_dir, "Data_01_Raw_Input.csv"), row.names = FALSE)
    if (!is.null(rv$processed_data)) write.csv(rv$processed_data, file.path(export_dir, "Data_02_Preprocessed.csv"), row.names = FALSE)
    if (!is.null(rv$data_to_download$cv_metrics_summary)) write.csv(rv$data_to_download$cv_metrics_summary, file.path(export_dir, "Table_01_CV_Metrics_Summary.csv"), row.names = FALSE)
    if (!is.null(rv$data_to_download$cv_all_folds_predictions)) write.csv(rv$data_to_download$cv_all_folds_predictions, file.path(export_dir, "Data_03_CV_Raw_Predictions.csv"), row.names = FALSE)
    if (!is.null(rv$data_to_download$shap_global_importance)) write.csv(rv$data_to_download$shap_global_importance, file.path(export_dir, "Table_02_SHAP_Feature_Importance.csv"), row.names = FALSE)
    if (!is.null(rv$data_to_download$shap_global_values)) write.csv(rv$data_to_download$shap_global_values, file.path(export_dir, "Data_04_SHAP_Global_Matrix.csv"), row.names = FALSE)
    if (!is.null(rv$data_to_download$validation_predictions)) write.csv(rv$data_to_download$validation_predictions, file.path(export_dir, "Data_05_Validation_Predictions.csv"), row.names = FALSE)
    if (!is.null(rv$comp_metrics)) write.csv(rv$comp_metrics, file.path(export_dir, "Table_03_Comparison_Metrics.csv"), row.names = FALSE)
    if (!is.null(rv$comp_stats)) write.csv(rv$comp_stats, file.path(export_dir, "Table_04_Comparison_Stats_Tests.csv"), row.names = FALSE)
    
    # --- 2. Final Model Details & Clinical Utility Metrics ---
    if (!is.null(rv$deployed_model_fit) && !is.null(rv$processed_data)) {
      features <- rv$deployed_model_fit$subFeature
      
      write.csv(data.frame(Selected_Features = features), file.path(export_dir, "Table_05_Final_Model_Features.csv"), row.names = FALSE)
      
      tryCatch({
        train_preds <- CalPredictScore(rv$deployed_model_fit, rv$processed_data)
        train_labels <- rv$processed_data[[rv$target_var]]
        roc_obj <- pROC::roc(train_labels, train_preds, quiet = TRUE)
        coords_best <- pROC::coords(roc_obj, "best", ret = c("threshold", "specificity", "sensitivity", "ppv", "npv"), best.method = "youden")
        write.csv(as.data.frame(coords_best), file.path(export_dir, "Table_06_Optimal_Cutoff_Metrics.csv"), row.names = FALSE)
      }, error = function(e) { NULL })
      
      tryCatch({
        if (length(features) > 0) {
          form <- as.formula(paste0("`", rv$target_var, "` ~ ", paste0("`", features, "`", collapse = " + ")))
          glm_fit <- glm(form, data = rv$processed_data, family = "binomial")
          glm_res <- broom::tidy(glm_fit, exponentiate = TRUE, conf.int = TRUE) %>%
            dplyr::rename(OR = estimate, P_Value = p.value, CI_Lower = conf.low, CI_Upper = conf.high) %>%
            dplyr::select(term, OR, CI_Lower, CI_Upper, P_Value)
          write.csv(glm_res, file.path(export_dir, "Table_07_Multivariate_Logistic_OR.csv"), row.names = FALSE)
        }
      }, error = function(e) { NULL })
      
      summary_text <- c(
        "=========================================",
        "     Machine Learning Project Summary    ",
        "=========================================",
        paste("Date Exported:", Sys.time()),
        paste("Target Variable:", rv$target_var),
        paste("Deployed Algorithm (Ensemble):", rv$deployed_model_name),
        paste("Total Features Selected:", length(features)),
        "-----------------------------------------",
        "Selected Features List:",
        paste(features, collapse = ", ")
      )
      writeLines(summary_text, file.path(export_dir, "Report_01_Model_Summary.txt"))
    }
    
    # --- 3. Export Standard ggplot2 Visualizations ---
    save_pub_plot <- function(plot_obj, file_name, w = 10, h = 8) {
      if (!is.null(plot_obj)) {
        tryCatch({
          ggsave(filename = file.path(export_dir, paste0(file_name, ".png")), 
                 plot = plot_obj, width = w, height = h, 
                 dpi = 300, bg = "white", device = "png")
        }, error = function(e) { NULL }) 
      }
    }
    
    save_pub_plot(rv$plot_objects$forest, "Fig_02_CV_Performance_Forest")
    save_pub_plot(rv$plot_objects$roc, "Fig_03_CV_ROC_Curve")
    save_pub_plot(rv$plot_objects$calibration, "Fig_04_CV_Calibration_Curve")
    
    if (!is.null(rv$shapviz_global)) {
      save_pub_plot(sv_importance(rv$shapviz_global, kind = "beeswarm") + theme_bw(base_size = 14), "Fig_05_Global_SHAP_Beeswarm")
      save_pub_plot(sv_importance(rv$shapviz_global, kind = "bar", show_numbers = TRUE) + theme_bw(base_size = 14), "Fig_06_Global_SHAP_Barplot")
    }
    
    if (!is.null(rv$shapviz_individual)) {
      save_pub_plot(sv_waterfall(rv$shapviz_individual) + theme_minimal(base_size = 14), "Fig_07_Local_SHAP_Waterfall", w = 8, h = 6)
      save_pub_plot(sv_force(rv$shapviz_individual) + theme_minimal(base_size = 14), "Fig_08_Local_SHAP_Force", w = 10, h = 4)
    }
    
    if (!is.null(rv$val_results)) {
      val_roc <- ggroc(rv$val_results$roc_obj) + theme_minimal(base_size = 14) + labs(title = "External Validation ROC") + geom_segment(aes(x=1, xend=0, y=0, yend=1), color="grey", linetype="dashed")
      save_pub_plot(val_roc, "Fig_09_Validation_ROC")
      
      val_prc <- autoplot(rv$val_results$pr_curve_data) + theme_minimal(base_size = 14) + labs(title = "External Validation PR Curve")
      save_pub_plot(val_prc, "Fig_10_Validation_PRC")
      
      val_cal <- ggplot(rv$val_results$results_df, aes(x = prob, y = as.numeric(as.character(truth)))) + geom_smooth(method = "loess", se = TRUE, color = "blue") + geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "red") + theme_minimal(base_size = 14)
      save_pub_plot(val_cal, "Fig_11_Validation_Calibration")
    }
    
    if (!is.null(rv$comp_model1_data) && !is.null(rv$comp_model2_data)) {
      save_pub_plot(sv_importance(rv$comp_model1_data$shapviz_global, kind = "bar") + theme_bw(), "Fig_12_Compare_ModelA_Importance")
      save_pub_plot(sv_importance(rv$comp_model2_data$shapviz_global, kind = "bar") + theme_bw(), "Fig_13_Compare_ModelB_Importance")
    }
    
    # --- 4. Export ComplexHeatmap Graphics ---
    if (!is.null(rv$cv_results) && nrow(rv$cv_results) > 0) {
      plot_file <- file.path(export_dir, "Fig_01_CV_Model_Screening_Heatmap.png")
      png(plot_file, width = 10, height = max(8, 2 + nrow(rv$cv_results) * 0.25), units = "in", res = 300)
      
      tryCatch({
        plot_data <- rv$cv_results %>% dplyr::select(model, auc_mean, brier_mean, f1_mean) %>% arrange(desc(auc_mean)) %>% tibble::column_to_rownames("model")
        colnames(plot_data) <- c("AUC", "Brier", "F1")
        hm <- SimpleHeatmap(Metric_mat = plot_data, avg_Metric = plot_data$AUC, DatasetCol = c("AUC" = "#377EB8", "Brier" = "#4DAF4A", "F1" = "#984EA3"), barCol = "steelblue", cluster_columns = FALSE, cluster_rows = FALSE)
        ComplexHeatmap::draw(hm)
      }, error = function(e) {
      }, finally = {
        dev.off() 
      })
    }
    
    # --- 5. Archive compilation and environment reset ---
    owd <- getwd()
    setwd(temp_dir)
    on.exit(setwd(owd)) 
    
    zip::zip(zipfile = file, files = "ML_Project_Export")
  },
  contentType = "application/zip"
)


}

shinyApp(ui, server)