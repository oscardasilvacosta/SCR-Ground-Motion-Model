load_rf_ranger <- function() {
  lib <- Sys.getenv("RF_R_LIBRARY")
  if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
  if (!requireNamespace("ranger", quietly = TRUE)) stop("Install ranger; 0.17.0 is the reference version.")
  if (getRversion() != "4.4.2" || packageVersion("ranger") != "0.17.0") {
    warning("The reference environment is R 4.4.2 and ranger 0.17.0.")
  }
}

predictors <- c("Mw", "event_depth_km", "hypocentral_distance_km", "vs30_m_s", "forward_sin",
                "is_SCR", "fm_NF", "fm_TF", "fm_SS", "fm_O", "fm_U", "Rrup_km", "Rjb_km")

encode_inputs <- function(d) {
  base <- predictors[1:6]
  distance <- c("Rrup_km", "Rjb_km")
  required <- c(base, "fault_mechanism", distance)
  if (!nrow(d) || anyDuplicated(names(d)) || !all(required %in% names(d))) {
    stop("Provide data with the column names in example_inputs.csv.")
  }
  for (k in base) {
    if (!is.numeric(d[[k]]) || any(!is.finite(d[[k]]))) stop("Invalid or missing value in ", k)
  }
  if (any(d$Mw <= 0 | d$event_depth_km < 0 |
          d$hypocentral_distance_km + 1e-9 < d$event_depth_km | d$vs30_m_s <= 0 |
          abs(d$forward_sin) > 1 | !d$is_SCR %in% 0:1)) stop("Invalid input units or coding.")
  if (any(d$Mw < 4.5 | d$Mw > 7.6)) warning("Some magnitudes fall outside the training range, Mw 4.5-7.6.")
  for (k in distance) {
    if (is.logical(d[[k]]) && all(is.na(d[[k]]))) d[[k]] <- as.numeric(d[[k]])
    if (!is.numeric(d[[k]]) || any(!is.finite(d[[k]]) & !is.na(d[[k]]))) stop("Invalid distance in ", k)
  }
  supplied <- !is.na(d$Rrup_km) & d$Rrup_km != -1
  jb_supplied <- !is.na(d$Rjb_km) & d$Rjb_km != -1
  if (any(supplied != jb_supplied)) stop("Supply both Rrup_km and Rjb_km, or leave both blank.")
  if (any(d$Rrup_km[supplied] < 0 | d$Rjb_km[supplied] < 0 |
          d$Rrup_km[supplied] < d$Rjb_km[supplied] - 0.02)) {
    stop("Require nonnegative rupture distances and Rrup >= Rjb (0.02 km rounding tolerance).")
  }
  d[!supplied, distance] <- -1
  d$rupture_distances_used <- supplied

  codes <- c("NF", "TF", "SS", "O", "U")
  alias <- c(nf="NF", normal="NF", tf="TF", reverse="TF", thrust="TF", ss="SS", strikeslip="SS",
             o="O", oblique="O", u="U", undefined="U", unknown="U")
  fm <- unname(alias[gsub("[^a-z]", "", tolower(d$fault_mechanism))])
  if (anyNA(fm)) stop("Unknown fault mechanism; use NF, TF, SS, O or U.")
  for (code in codes) d[[paste0("fm_", code)]] <- as.integer(fm == code)
  d
}

predict_rf_pga <- function(model, d) {
  stopifnot(identical(model$features, predictors), inherits(model$forest, "ranger.forest"))
  p <- as.numeric(predict(model$forest, data = d[predictors], num.threads = 1L)$predictions)
  stopifnot(length(p) == nrow(d), all(is.finite(p) & p > 0))
  p
}
