script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
here <- dirname(normalizePath(script))
source(file.path(here, "model.R"))
load_rf_ranger()

m <- readRDS(file.path(here, "rfPGA1.1_FULL.rds"))
stopifnot(m$n_training == 9553L, m$forest$num.trees == 560L)
d <- read.csv(file.path(here, "example_inputs.csv"))
x <- encode_inputs(d)
stopifnot(identical(x$rupture_distances_used, c(TRUE, FALSE, TRUE)),
          x$Rrup_km[2] == -1, x$Rjb_km[2] == -1, x$Rjb_km[3] == 0,
          identical(rowSums(x[grep("^fm_", names(x))]), rep(1, nrow(x))))
p <- predict_rf_pga(m, x)
stopifnot(max(abs(p - c(8.98342895182672, 10.1896900854659, 34.370599813806))) < 1e-10)

sentinel <- d
sentinel[2, c("Rrup_km", "Rjb_km")] <- -1
stopifnot(identical(encode_inputs(sentinel), x))
partial <- d
partial$Rjb_km[1] <- NA
err <- tryCatch(encode_inputs(partial), error = conditionMessage)
stopifnot(is.character(err), grepl("Supply both", err, fixed = TRUE))
cat("PASS: fitted forest, synthetic predictions, fault encoding and paired rupture distances.\n")
