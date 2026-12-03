args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L || file.exists(args[2])) stop("Usage: Rscript export_inference.R PRIVATE_FULL.rds NEW_PUBLIC.rds")
m <- readRDS(args[1])
forest <- m$forest$forest
stopifnot(m$n_training == 9553L, forest$num.trees == 560L, inherits(forest, "ranger.forest"))
safe_fields <- c("num.trees", "child.nodeIDs", "split.varIDs", "split.values", "is.ordered",
                 "independent.variable.names", "treetype")
stopifnot(setequal(names(forest), safe_fields),
          identical(m$features, forest$independent.variable.names),
          is.null(attr(forest, "data")))
saveRDS(list(model = "rfPGA1.1", forest = forest, features = m$features,
             target = "Maximum horizontal component PGA (%g)", n_training = m$n_training), args[2])
