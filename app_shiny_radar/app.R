# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

# app.R - Panel en tiempo real del radar HB100 + ESP32-S3 (versión mejorada).
# Lee los archivos que escribe registrar_campo.py (carpeta "campo", al lado de esta carpeta).
# Uso: desde la carpeta radar_hb100 ->  shiny::runApp("app_shiny_radar")
# Solo necesita el paquete shiny (install.packages("shiny")). Gráficas en R base.
#
# Novedades respecto a la versión anterior:
#  - Selector de sesión (puedes revisar pruebas anteriores) y botón de pausa.
#  - Velocidad: unidades (km/h, m/s, mph), corrección por ángulo, alerta de exceso,
#    gráfica en el tiempo, boxplot/histograma por clase y velocidad pico por evento.
#  - Diagnóstico: energía de la señal, tiempo de cálculo vs. límite de 1 s, distribución de
#    clases y de confianza, contadores acumulados, eventos por minuto.
#  - Resultados: precisión y recall por clase, exactitud global y matriz de confusión en heatmap.
library(shiny)

CARPETA <- Sys.getenv("RADAR_CAMPO", unset = "../campo")
COLORES <- c(automovil = "#d95f02", persona = "#1b9e77", persona_corriendo = "#7570b3", ruido = "#999999")
FACTOR_UNIDAD <- c("km/h" = 1, "m/s" = 1 / 3.6, "mph" = 0.621371)

# ---------- utilidades ----------
nz <- function(x, def) if (is.null(x) || length(x) == 0 || is.na(x[1])) def else x

col_clase <- function(x) {
  v <- unname(COLORES[as.character(x)])
  v[is.na(v)] <- "#333333"
  v
}

archivo_reciente <- function(patron) {
  f <- list.files(CARPETA, pattern = patron, full.names = TRUE)
  if (length(f) == 0) return(NA_character_)
  f[which.max(file.mtime(f))]
}

lista_sesiones <- function() {
  f <- list.files(CARPETA, pattern = "^ventanas_.*\\.csv$", full.names = TRUE)
  if (length(f) == 0) return(character(0))
  basename(f[order(file.mtime(f), decreasing = TRUE)])
}

archivo_sesion <- function(sel) {          # "auto" = la más reciente
  if (is.null(sel) || identical(sel, "auto")) return(archivo_reciente("^ventanas_.*\\.csv$"))
  f <- file.path(CARPETA, sel)
  if (file.exists(f)) f else NA_character_
}

hermano <- function(f, prefijo) {          # ventanas_X.csv -> prefijo_X.csv (misma sesion)
  if (is.na(f)) return(NA_character_)
  file.path(dirname(f), sub("^ventanas_", paste0(prefijo, "_"), basename(f)))
}

leer_seguro <- function(f) {
  if (is.na(f) || !file.exists(f)) return(NULL)
  tryCatch(read.csv(f, stringsAsFactors = FALSE, fill = TRUE), error = function(e) NULL)
}

marcas_validas <- function(m) {            # aplica las marcas DESHACER
  if (is.null(m) || nrow(m) == 0) return(character(0))
  pila <- character(0)
  for (x in m$clase_real) {
    if (is.na(x)) next
    if (x == "DESHACER") { if (length(pila) > 0) pila <- pila[-length(pila)] } else pila <- c(pila, x)
  }
  pila
}

# Convierte tipos, descarta filas incompletas y agrega la columna de tiempo "t".
preparar <- function(d) {
  if (is.null(d) || nrow(d) == 0 || !all(c("id", "prob", "clase") %in% names(d))) return(NULL)
  num <- intersect(c("id", "prob", "desv", "ms", "vel_kmh", "f_dopp_hz", "contraste_db",
                     grep("^(p|n)_", names(d), value = TRUE)), names(d))
  for (j in num) d[[j]] <- suppressWarnings(as.numeric(d[[j]]))
  d <- d[!is.na(d$id) & !is.na(d$prob), , drop = FALSE]
  if (nrow(d) == 0) return(NULL)
  d$t <- if ("fecha_hora" %in% names(d))
    as.POSIXct(strptime(d$fecha_hora, "%Y-%m-%dT%H:%M:%OS")) else rep(as.POSIXct(NA), nrow(d))
  d
}

valor_ult <- function(d, col) if (col %in% names(d)) d[[col]][nrow(d)] else NA_real_
fmt <- function(x, f = "%.0f") if (is.na(x)) "-" else sprintf(f, x)

x_tiempo <- function(d) {
  if (sum(!is.na(d$t)) > 1) list(x = d$t, lab = "hora") else list(x = seq_len(nrow(d)), lab = "ventana")
}

# Eventos = ventanas donde sube algún contador n_* (menos ruido). Velocidad pico = máximo
# de esa ventana y las dos anteriores (el pico suele quedar justo antes de que la placa cuente).
eventos_df <- function(d) {
  nc <- grep("^n_", names(d))
  nc <- nc[names(d)[nc] != "n_ruido"]
  if (length(nc) == 0 || nrow(d) < 2) return(NULL)
  M <- matrix(sapply(nc, function(j) c(0, diff(d[[j]]))), nrow = nrow(d))
  M[is.na(M)] <- 0
  inc <- which(rowSums(M > 0) > 0)
  if (length(inc) == 0) return(NULL)
  cls <- sub("^n_", "", names(d)[nc])[max.col(M[inc, , drop = FALSE], ties.method = "first")]
  vp <- vapply(inc, function(i) {
    v <- d$vel[max(1, i - 2):i]
    if (all(is.na(v))) NA_real_ else max(v, na.rm = TRUE)
  }, numeric(1))
  hora <- if ("fecha_hora" %in% names(d)) substr(d$fecha_hora[inc], 12, 19) else as.character(inc)
  data.frame(t = d$t[inc], hora = hora, clase = cls, prob = d$prob[inc], vel_pico = vp,
             stringsAsFactors = FALSE)
}

# Matriz de confusión -> matriz numérica con nombres de fila (si la 1a columna es texto).
matriz_num <- function(m) {
  if (is.null(m) || nrow(m) == 0) return(NULL)
  if (!is.numeric(m[[1]])) { rn <- as.character(m[[1]]); m <- m[-1] } else rn <- as.character(seq_len(nrow(m)))
  m <- m[vapply(m, is.numeric, logical(1))]
  if (ncol(m) == 0) return(NULL)
  x <- as.matrix(m)
  rownames(x) <- rn
  x
}

CLASES_EVAL <- c("automovil", "persona", "persona_corriendo")   # las que evalua evaluar_campo.py

# La matriz de evaluar_campo.py tiene filas extra: "otro" (marcas de algo no entrenado) y
# "ninguno" (eventos de la placa sin marca = falsos positivos); y la columna "ninguno" (no detectado).
conteos_matriz <- function(x) {
  if (is.null(x)) return(NULL)
  cl <- intersect(CLASES_EVAL, rownames(x))
  if (length(cl) == 0) return(NULL)
  cc <- intersect(cl, colnames(x))
  cols_placa <- setdiff(colnames(x), "ninguno")
  list(reales = sum(x[cl, , drop = FALSE]),
       ok = sum(x[cbind(cc, cc)]),
       fp = if ("ninguno" %in% rownames(x)) sum(x["ninguno", , drop = FALSE]) else 0,
       otro = if ("otro" %in% rownames(x)) sum(x["otro", cols_placa, drop = FALSE]) else 0)
}

# Ruta de un archivo que escribe evaluar_campo.py para la sesion f (ventanas_X.csv).
# regla "corridas": resumen_X.csv, matriz_X.csv, eventos_X.csv; regla "placa": resumen_placa_X.csv, ...
ruta_res <- function(f, tipo, regla) {
  if (is.na(f)) return(NA_character_)
  pref <- if (identical(regla, "placa")) "placa_" else ""
  file.path(dirname(f), sub("^ventanas_", paste0(tipo, "_", pref), basename(f)))
}

CSS <- "
.estado{padding:10px 18px;background:#fafafa;border:1px solid #e3e3e3;border-radius:6px}
.estado-clase{font-size:44px;font-weight:bold;line-height:1.1}
.estado-vel{font-size:30px}
.alerta{margin-top:6px;padding:6px 10px;background:#c0392b;color:#fff;font-weight:bold;border-radius:4px;display:inline-block}
.aviso{margin-top:6px;color:#8a6d00}
.aviso-rojo{margin-top:6px;color:#a00}
.kpis{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}
.kpi{flex:1 1 120px;padding:8px 12px;background:#f3f6f9;border-radius:6px}
.kpi-v{font-size:24px;font-weight:bold}
.kpi-l{font-size:12px;color:#666}
"

ui <- fluidPage(
  tags$head(tags$style(HTML(CSS))),
  titlePanel("Radar Doppler HB100: clasificación en tiempo real"),
  sidebarLayout(
    sidebarPanel(width = 3,
      selectInput("sesion", "Sesión", choices = c("Más reciente (en vivo)" = "auto")),
      checkboxInput("pausa", "Pausar (congelar la pantalla)", FALSE),
      sliderInput("n_vent", "Ventanas en las gráficas de tiempo", min = 30, max = 600, value = 120, step = 10),
      hr(), h5("Velocidad"),
      selectInput("unidad", "Unidad", names(FACTOR_UNIDAD)),
      sliderInput("angulo", "Ángulo entre el eje del radar y la trayectoria (°)", min = 0, max = 75, value = 0, step = 5),
      actionButton("usar_ang", "Usar el ángulo máx. de la sesión"),
      helpText("El HB100 mide solo la componente radial. Velocidad real = radial / cos(ángulo). Con 0° no se corrige nada; con 15° la corrección es de +3.5 % como máximo."),
      numericInput("umbral", "Alerta de exceso para automóvil (km/h)", value = 60, min = 5, max = 300),
      hr(),
      sliderInput("umbral_conf", "Confianza mínima aceptable", min = 0.3, max = 0.95, value = 0.6, step = 0.05),
      hr(),
      downloadButton("descargar", "Ventanas (CSV)"),
      br(), br(),
      downloadButton("descargar_ev", "Eventos (CSV)")
    ),
    mainPanel(width = 9,
      tabsetPanel(
        tabPanel("En vivo",
          br(), uiOutput("meta_info"), uiOutput("estado"), uiOutput("kpis"),
          fluidRow(
            column(5, h4("Probabilidades de la última ventana"), plotOutput("probs", height = "260px")),
            column(7, h4("Probabilidad de la clase predicha"), plotOutput("linea", height = "260px"))
          ),
          h4("Velocidad en el tiempo"), plotOutput("vel_t", height = "260px"),
          h4("Eventos contados por la placa vs. marcados por ti"), tableOutput("contadores"),
          h4("Últimos eventos contados (velocidad pico, componente radial)"), tableOutput("eventos")
        ),
        tabPanel("Velocidad",
          br(),
          fluidRow(
            column(7, h4("Velocidad por clase (ventanas con velocidad)"), plotOutput("vel_box", height = "300px")),
            column(5, h4("Distribución de velocidades"), plotOutput("vel_hist", height = "300px"))
          ),
          h4("Resumen por clase"), tableOutput("vel_stats"),
          helpText("Cada ventana cuenta una vez; un mismo vehículo puede aportar varias ventanas seguidas.")
        ),
        tabPanel("Diagnóstico",
          br(),
          fluidRow(
            column(4, h4("Desviación de la señal (energía)"), plotOutput("desv_t", height = "240px")),
            column(4, h4("Tiempo de cálculo por ventana"), plotOutput("ms_t", height = "240px")),
            column(4, h4("Contraste (dB)"), plotOutput("contraste_t", height = "240px"))
          ),
          fluidRow(
            column(4, h4("Ventanas por clase"), plotOutput("dist_clases", height = "240px")),
            column(4, h4("Confianza de las predicciones"), plotOutput("dist_conf", height = "240px")),
            column(4, h4("Eventos por minuto"), plotOutput("ev_min", height = "240px"))
          ),
          h4("Contadores acumulados de la placa (toda la sesión)"), plotOutput("acum", height = "260px")
        ),
        tabPanel("Resultados de la prueba",
          br(), uiOutput("aviso_res"),
          radioButtons("regla", "Cómo se cuentan los eventos", inline = TRUE,
                       choices = c("Corridas (recomendada)" = "corridas", "Contadores de la placa" = "placa")),
          uiOutput("exactitud"),
          h4("Resumen por clase (calculado por evaluar_campo.py)"), tableOutput("resumen"),
          h4("Matriz de confusión de eventos (filas = lo que pasó, columnas = lo que contó la placa)"),
          fluidRow(
            column(6, tableOutput("matriz")),
            column(6, plotOutput("heat", height = "320px"))
          ),
          h4("Eventos con error (falsos positivos, no detectados y confundidos)"), tableOutput("errores")
        )
      )
    )
  )
)

server <- function(input, output, session) {

  # ---- selector de sesión: se actualiza solo cuando cambia la lista de archivos ----
  lista_prev <- NULL
  observe({
    invalidateLater(3000, session)
    fs <- lista_sesiones()
    if (identical(fs, lista_prev)) return()
    lista_prev <<- fs
    actual <- isolate(input$sesion)
    ch <- c("Más reciente (en vivo)" = "auto", setNames(fs, fs))
    updateSelectInput(session, "sesion", choices = ch,
                      selected = if (!is.null(actual) && actual %in% ch) actual else "auto")
  })
  observeEvent(input$sesion, updateCheckboxInput(session, "pausa", value = FALSE), ignoreInit = TRUE)

  # ---- datos: ventanas + marcas de la sesión elegida, releídos solo si cambian los archivos ----
  vivo <- reactivePoll(1000, session,
    checkFunc = function() {
      f <- archivo_sesion(input$sesion)
      if (is.na(f)) return("")
      m <- hermano(f, "marcas")
      paste(f, file.mtime(f), file.size(f),
            if (file.exists(m)) paste(file.mtime(m), file.size(m)) else "")
    },
    valueFunc = function() {
      f <- archivo_sesion(input$sesion)
      list(f = f,
           d = preparar(leer_seguro(f)),
           mar = marcas_validas(leer_seguro(hermano(f, "marcas"))))
    })

  congelado <- reactiveVal(NULL)
  observeEvent(input$pausa, {
    if (isTRUE(input$pausa)) congelado(isolate(vivo())) else congelado(NULL)
  }, ignoreInit = TRUE)
  datos <- reactive({
    if (isTRUE(input$pausa) && !is.null(congelado())) congelado() else vivo()
  })

  # Velocidad corregida por ángulo y convertida a la unidad elegida.
  dv <- reactive({
    d <- datos()$d
    req(d)
    v <- if ("vel_kmh" %in% names(d)) d$vel_kmh else rep(NA_real_, nrow(d))
    ang <- min(nz(input$angulo, 0), 75) * pi / 180
    d$vel_kmh_c <- v / cos(ang)
    d$vel <- d$vel_kmh_c * FACTOR_UNIDAD[[nz(input$unidad, "km/h")]]
    d
  })
  unidad <- reactive(nz(input$unidad, "km/h"))
  eventos <- reactive(eventos_df(dv()))
  ult_n <- reactive(nz(input$n_vent, 120))

  # Metadatos que guarda registrar_campo.py (metadata_<sesion>.json); jsonlite viene con shiny.
  meta <- reactive({
    f <- datos()$f
    if (is.null(f) || is.na(f)) return(NULL)
    m <- file.path(dirname(f), sub("^ventanas_", "metadata_", sub("\\.csv$", ".json", basename(f))))
    if (!file.exists(m)) return(NULL)
    tryCatch(jsonlite::fromJSON(m), error = function(e) NULL)
  })
  output$meta_info <- renderUI({
    m <- meta()
    if (is.null(m)) return(NULL)
    g <- function(x) if (is.null(x) || length(x) == 0 || identical(as.character(x), "")) NULL else as.character(x)
    partes <- c(g(m$sesion), g(m$lugar),
                if (!is.null(g(m$angulo_max_deg))) paste0("ángulo máx. ", m$angulo_max_deg, "°"),
                if (!is.null(g(m$distancia_paso_m))) paste0("paso a ", m$distancia_paso_m, " m"),
                g(m$notas))
    div(style = "color:#666;margin-bottom:6px", paste("Sesión:", paste(partes, collapse = " · ")))
  })
  observeEvent(input$usar_ang, {
    a <- suppressWarnings(as.numeric(meta()$angulo_max_deg))
    if (length(a) == 1 && !is.na(a))
      updateSliderInput(session, "angulo", value = min(75, max(0, round(a / 5) * 5)))
  })

  viejo <- reactive({                      # ¿se detuvo el registro? (solo sesión en vivo)
    invalidateLater(2000, session)
    d <- vivo()$d
    if (is.null(d) || !identical(nz(input$sesion, "auto"), "auto")) return(FALSE)
    t <- d$t[nrow(d)]
    !is.na(t) && as.numeric(difftime(Sys.time(), t, units = "secs")) > 5
  })

  # ---- pestaña En vivo ----
  output$estado <- renderUI({
    if (is.null(datos()$d))
      return(div(style = "font-size:22px;color:#a00", "Sin datos: ¿está corriendo registrar_campo.py?"))
    d <- dv()
    ult <- d[nrow(d), ]
    clase <- as.character(ult$clase)
    col <- if (clase %in% names(COLORES)) COLORES[[clase]] else "#333333"
    hay_vel <- !is.na(ult$vel)
    hay_f <- !is.na(valor_ult(d, "f_dopp_hz"))
    alerta <- identical(clase, "automovil") && !is.na(ult$vel_kmh_c) && ult$vel_kmh_c > nz(input$umbral, 60)
    div(class = "estado", style = paste0("border-left:8px solid ", col),
      div(class = "estado-clase", style = paste0("color:", col), toupper(gsub("_", " ", clase))),
      div(sprintf("probabilidad %.0f %%  |  desviación de la ventana %s cuentas  |  %s ms de cálculo por ventana",
                  100 * ult$prob, fmt(valor_ult(d, "desv"), "%.1f"), fmt(valor_ult(d, "ms")))),
      if (hay_vel)
        div(class = "estado-vel", style = paste0("color:", col),
            sprintf("velocidad ≈ %.0f %s", ult$vel, unidad()),
            if (hay_f) span(style = "font-size:16px", sprintf("  (%.0f Hz Doppler)", valor_ult(d, "f_dopp_hz")))),
      if (alerta) div(class = "alerta", sprintf("EXCESO DE VELOCIDAD: %.0f km/h > %.0f km/h", ult$vel_kmh_c, nz(input$umbral, 60))),
      if (isTRUE(input$pausa)) div(class = "aviso", "Pantalla en pausa"),
      if (viejo()) div(class = "aviso-rojo", "Sin datos nuevos desde hace más de 5 s")
    )
  })

  output$kpis <- renderUI({
    if (is.null(datos()$d)) return(NULL)
    d <- dv()
    nc <- grep("^n_", names(d), value = TRUE)
    nc <- nc[nc != "n_ruido"]
    total <- sum(unlist(d[nrow(d), nc]), na.rm = TRUE)
    dur <- if (all(is.na(d$t))) NA_real_ else
      as.numeric(difftime(max(d$t, na.rm = TRUE), min(d$t, na.rm = TRUE), units = "mins"))
    baja <- 100 * mean(d$prob < nz(input$umbral_conf, 0.6))
    vmax <- if (all(is.na(d$vel))) NA_real_ else max(d$vel, na.rm = TRUE)
    ms_med <- if ("ms" %in% names(d) && any(!is.na(d$ms))) median(d$ms, na.rm = TRUE) else NA_real_
    kpi <- function(v, l) div(class = "kpi", div(class = "kpi-v", v), div(class = "kpi-l", l))
    div(class = "kpis",
      kpi(nrow(d), "ventanas registradas"),
      kpi(fmt(dur, "%.1f min"), "duración de la sesión"),
      kpi(total, "eventos contados por la placa"),
      kpi(paste(fmt(vmax), unidad()), "velocidad máxima"),
      kpi(fmt(baja, "%.0f %%"), "ventanas con baja confianza"),
      kpi(paste(fmt(ms_med), "ms"), "cálculo (mediana)"))
  })

  output$probs <- renderPlot({
    d <- datos()$d
    req(d)
    ult <- d[nrow(d), ]
    p <- unlist(ult[grep("^p_", names(ult))])
    req(length(p) > 0)
    names(p) <- sub("^p_", "", names(p))
    par(mar = c(6, 4, 1, 1))
    barplot(p, col = col_clase(names(p)), ylim = c(0, 1), ylab = "probabilidad", las = 2, cex.names = 0.8)
  })

  output$linea <- renderPlot({
    d <- tail(dv(), ult_n())
    xt <- x_tiempo(d)
    par(mar = c(4, 4, 1, 1))
    plot(xt$x, d$prob, type = "l", col = "grey75", ylim = c(0, 1.05), xlab = xt$lab,
         ylab = "probabilidad de la clase predicha")
    points(xt$x, d$prob, pch = 19, col = col_clase(d$clase))
    abline(h = nz(input$umbral_conf, 0.6), lty = 2, col = "grey40")
    legend("bottomleft", legend = names(COLORES), col = COLORES, pch = 19, horiz = TRUE, cex = 0.8, bty = "n")
  })

  output$vel_t <- renderPlot({
    d <- tail(dv(), ult_n())
    req(any(!is.na(d$vel)))
    xt <- x_tiempo(d)
    um <- nz(input$umbral, 60) * FACTOR_UNIDAD[[unidad()]]
    ok <- !is.na(d$vel)
    par(mar = c(4, 4, 1, 1))
    plot(xt$x, d$vel, type = "n", ylim = c(0, max(c(d$vel, um), na.rm = TRUE) * 1.15), xlab = xt$lab,
         ylab = paste0(if (nz(input$angulo, 0) > 0) "velocidad corregida (" else "velocidad radial (", unidad(), ")"))
    lines(xt$x[ok], d$vel[ok], col = "grey75")
    points(xt$x[ok], d$vel[ok], pch = 19, col = col_clase(d$clase[ok]))
    abline(h = um, col = "#c0392b", lty = 2)
    legend("topleft", legend = c(names(COLORES), "umbral de alerta"), col = c(COLORES, "#c0392b"),
           pch = c(rep(19, length(COLORES)), NA), lty = c(rep(NA, length(COLORES)), 2),
           horiz = TRUE, cex = 0.75, bty = "n")
  })

  output$contadores <- renderTable({
    d <- datos()$d
    req(d)
    ult <- d[nrow(d), ]
    n <- unlist(ult[grep("^n_", names(ult))])
    req(length(n) > 0)
    nombres <- sub("^n_", "", names(n))
    mar <- datos()$mar
    marcado <- vapply(nombres, function(c) sum(mar == c), integer(1))
    tab <- data.frame(clase = nombres, placa = as.integer(n), marcado = as.integer(marcado))
    tab <- tab[tab$clase != "ruido", , drop = FALSE]
    tab$diferencia <- tab$placa - tab$marcado
    rbind(tab, data.frame(clase = "otro (no entrenado)", placa = NA, marcado = sum(mar == "otro"), diferencia = NA))
  }, digits = 0, na = "-")

  output$eventos <- renderTable({
    ev <- eventos()
    if (is.null(ev)) return(data.frame(mensaje = "Todavía no hay eventos"))
    ev <- tail(ev, 10)
    ev <- ev[rev(seq_len(nrow(ev))), , drop = FALSE]
    out <- data.frame(hora = ev$hora, clase = ev$clase, prob = round(ev$prob, 2))
    out[[paste0("vel_pico_", unidad())]] <- round(ev$vel_pico, 1)
    out
  }, na = "-")

  # ---- pestaña Velocidad ----
  datos_vel <- reactive({
    d <- dv()
    d <- d[!is.na(d$vel) & d$clase != "ruido", , drop = FALSE]
    req(nrow(d) > 0)
    d$clase <- factor(d$clase)
    d
  })

  output$vel_box <- renderPlot({
    d <- datos_vel()
    par(mar = c(5, 4, 1, 1))
    boxplot(vel ~ clase, data = d, col = col_clase(levels(d$clase)), ylab = paste0("velocidad (", unidad(), ")"),
            xlab = "", outline = FALSE)
    stripchart(vel ~ clase, data = d, vertical = TRUE, method = "jitter", add = TRUE,
               pch = 16, col = adjustcolor("black", alpha.f = 0.25))
  })

  output$vel_hist <- renderPlot({
    d <- datos_vel()
    par(mar = c(5, 4, 1, 1))
    hist(d$vel, breaks = "FD", col = "#9ecae1", border = "white", main = "",
         xlab = paste0("velocidad (", unidad(), ")"), ylab = "ventanas")
  })

  output$vel_stats <- renderTable({
    d <- datos_vel()
    out <- do.call(rbind, lapply(split(d$vel, d$clase), function(v)
      data.frame(ventanas = length(v), media = mean(v), mediana = median(v),
                 p95 = unname(quantile(v, 0.95)), maximo = max(v))))
    out <- cbind(clase = rownames(out), out)
    names(out)[3:6] <- paste0(names(out)[3:6], " (", unidad(), ")")
    out
  }, digits = 1)

  # ---- pestaña Diagnóstico ----
  output$desv_t <- renderPlot({
    d <- tail(dv(), ult_n())
    req("desv" %in% names(d), any(!is.na(d$desv)))
    xt <- x_tiempo(d)
    par(mar = c(4, 4, 1, 1))
    plot(xt$x, d$desv, type = "l", col = "#3182bd", xlab = xt$lab, ylab = "desviación (cuentas)")
    abline(h = median(d$desv, na.rm = TRUE), lty = 2, col = "grey50")
  })

  output$ms_t <- renderPlot({
    d <- tail(dv(), ult_n())
    req("ms" %in% names(d), any(!is.na(d$ms)))
    xt <- x_tiempo(d)
    par(mar = c(4, 4, 1, 1))
    plot(xt$x, d$ms, type = "l", col = "#756bb1", ylim = c(0, max(d$ms, 1200, na.rm = TRUE)),
         xlab = xt$lab, ylab = "ms por ventana")
    abline(h = 1040, lty = 2, col = "#c0392b")
    legend("topleft", legend = "1.04 s (duración de la ventana)", lty = 2, col = "#c0392b", bty = "n", cex = 0.8)
  })

  output$contraste_t <- renderPlot({
    d <- tail(dv(), ult_n())
    req("contraste_db" %in% names(d), any(!is.na(d$contraste_db)))
    xt <- x_tiempo(d)
    par(mar = c(4, 4, 1, 1))
    plot(xt$x, d$contraste_db, type = "l", col = "#31a354", xlab = xt$lab, ylab = "contraste (dB)")
    abline(h = median(d$contraste_db, na.rm = TRUE), lty = 2, col = "grey50")
  })

  output$dist_clases <- renderPlot({
    d <- dv()
    tab <- 100 * table(d$clase) / nrow(d)
    par(mar = c(6, 4, 1, 1))
    barplot(tab, col = col_clase(names(tab)), ylab = "% de ventanas", las = 2, cex.names = 0.8)
  })

  output$dist_conf <- renderPlot({
    d <- dv()
    par(mar = c(4, 4, 1, 1))
    hist(d$prob, breaks = seq(0, 1, by = 0.05), col = "#9ecae1", border = "white", main = "",
         xlab = "probabilidad de la clase predicha", ylab = "ventanas")
    abline(v = nz(input$umbral_conf, 0.6), lty = 2, col = "#c0392b")
  })

  output$ev_min <- renderPlot({
    ev <- eventos()
    req(ev)
    ev <- ev[!is.na(ev$t), , drop = FALSE]
    req(nrow(ev) > 0)
    tab <- table(ev$clase, format(ev$t, "%H:%M"))
    tab <- tab[, tail(seq_len(ncol(tab)), 30), drop = FALSE]
    par(mar = c(5, 4, 1, 1))
    barplot(tab, col = col_clase(rownames(tab)), las = 2, cex.names = 0.7, ylab = "eventos",
            legend.text = TRUE, args.legend = list(x = "topleft", bty = "n", cex = 0.8))
  })

  output$acum <- renderPlot({
    d <- dv()
    req(nrow(d) > 1)
    nc <- grep("^n_", names(d), value = TRUE)
    nc <- nc[nc != "n_ruido"]
    req(length(nc) > 0)
    Y <- matrix(sapply(nc, function(j) d[[j]]), nrow = nrow(d))
    cls <- sub("^n_", "", nc)
    xt <- x_tiempo(d)
    par(mar = c(4, 4, 1, 1))
    matplot(xt$x, Y, type = "s", lty = 1, lwd = 2, col = col_clase(cls), xlab = xt$lab,
            ylab = "eventos acumulados")
    legend("topleft", legend = cls, col = col_clase(cls), lwd = 2, bty = "n", horiz = TRUE)
  })

  # ---- pestaña Resultados ----
  # evaluar_campo.py escribe resumen/matriz/eventos al terminar la prueba, con dos reglas:
  # "corridas" (sin prefijo) y "placa" (prefijo placa_).
  res_actual <- reactivePoll(2000, session,
    checkFunc = function() {
      f <- ruta_res(archivo_sesion(input$sesion), "resumen", nz(input$regla, "corridas"))
      if (is.na(f) || !file.exists(f)) "" else paste(f, file.mtime(f), file.size(f))
    },
    valueFunc = function() {
      f <- archivo_sesion(input$sesion)
      r <- nz(input$regla, "corridas")
      list(resumen = leer_seguro(ruta_res(f, "resumen", r)),
           matriz = leer_seguro(ruta_res(f, "matriz", r)),
           eventos = leer_seguro(ruta_res(f, "eventos", r)))
    })

  output$aviso_res <- renderUI({
    if (is.null(res_actual()$resumen))
      div(style = "color:#a60", "Los resultados aparecen al terminar la prueba (tecla q en registrar_campo.py).")
  })
  output$resumen <- renderTable({ req(res_actual()$resumen); res_actual()$resumen }, na = "-")
  output$matriz <- renderTable({ req(res_actual()$matriz); res_actual()$matriz }, na = "-")

  matriz_res <- reactive(matriz_num(res_actual()$matriz))

  output$exactitud <- renderUI({
    k <- conteos_matriz(matriz_res())
    if (is.null(k) || k$reales == 0) return(NULL)
    div(style = "font-size:18px;margin-bottom:8px",
        sprintf("Eventos reales bien detectados: %d de %d (%.0f %%)", as.integer(k$ok), as.integer(k$reales), 100 * k$ok / k$reales),
        br(), sprintf("Falsos positivos (la placa contó algo que no marcaste): %d", as.integer(k$fp)),
        br(), sprintf("Marcas \"otro\" que la placa contó como una clase entrenada: %d", as.integer(k$otro)))
  })

  output$errores <- renderTable({
    e <- res_actual()$eventos
    req(e, nrow(e) > 0)
    e <- e[which(e$clase_placa != e$clase_real), , drop = FALSE]
    if (nrow(e) == 0) return(data.frame(mensaje = "Sin errores: todos los eventos coinciden"))
    hh <- function(x) ifelse(is.na(x) | x == "", "-", substr(as.character(x), 12, 19))
    data.frame(hora_placa = hh(e$t_placa), clase_placa = e$clase_placa,
               hora_marca = hh(e$t_real), clase_real = e$clase_real,
               tipo = ifelse(e$clase_placa == "ninguno", "no detectado",
                      ifelse(e$clase_real == "ninguno", "falso positivo", "confundido")),
               stringsAsFactors = FALSE)
  })

  output$heat <- renderPlot({
    x <- matriz_res()
    req(x)
    nr <- nrow(x); nc <- ncol(x)
    par(mar = c(5, 9, 2, 1))
    image(x = seq_len(nc), y = seq_len(nr), z = t(x)[, nr:1, drop = FALSE],
          col = hcl.colors(20, "Blues", rev = TRUE), axes = FALSE, xlab = "lo que contó la placa", ylab = "")
    axis(1, at = seq_len(nc), labels = colnames(x), las = 2, cex.axis = 0.8)
    axis(2, at = seq_len(nr), labels = rev(rownames(x)), las = 1, cex.axis = 0.8)
    mtext("lo que pasó", side = 2, line = 7)
    box()
    for (i in seq_len(nr)) for (j in seq_len(nc))
      text(j, nr - i + 1, x[i, j], col = if (x[i, j] > max(x) / 2) "white" else "black", cex = 1.2)
  })

  # ---- descargas ----
  output$descargar <- downloadHandler(
    filename = function() basename(datos()$f),
    content = function(file) file.copy(datos()$f, file))

  output$descargar_ev <- downloadHandler(
    filename = function() paste0("eventos_vivo_", sub("^ventanas_", "", basename(datos()$f))),
    content = function(file) {
      ev <- eventos()
      if (is.null(ev)) ev <- data.frame(mensaje = "sin eventos")
      write.csv(ev[setdiff(names(ev), "t")], file, row.names = FALSE)
    })
}

shinyApp(ui, server)
