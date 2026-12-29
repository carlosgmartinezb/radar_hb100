# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

# app.R - Panel en tiempo real del radar HB100 + ESP32-S3.
# Lee los archivos que escribe registrar_campo.py (carpeta "campo", al lado de esta carpeta).
# Uso: desde la carpeta radar_hb100 ->  shiny::runApp("app_shiny_radar")
# Solo necesita el paquete shiny (install.packages("shiny")).
library(shiny)

CARPETA <- Sys.getenv("RADAR_CAMPO", unset = "../campo")
COLORES <- c(automovil = "#d95f02", persona = "#1b9e77", persona_corriendo = "#7570b3", ruido = "#999999")

archivo_reciente <- function(patron) {
  f <- list.files(CARPETA, pattern = patron, full.names = TRUE)
  if (length(f) == 0) return(NA_character_)
  f[which.max(file.mtime(f))]
}
hermano <- function(f, prefijo) {            # ventanas_X.csv -> prefijo_X.csv (misma sesion)
  if (is.na(f)) return(NA_character_)
  file.path(dirname(f), sub("^ventanas_", paste0(prefijo, "_"), basename(f)))
}
leer_seguro <- function(f) {
  if (is.na(f) || !file.exists(f)) return(NULL)
  tryCatch(read.csv(f, stringsAsFactors = FALSE, fill = TRUE), error = function(e) NULL)
}
marcas_validas <- function(m) {              # aplica las marcas DESHACER
  if (is.null(m) || nrow(m) == 0) return(character(0))
  pila <- character(0)
  for (x in m$clase_real) {
    if (x == "DESHACER") { if (length(pila) > 0) pila <- pila[-length(pila)] } else pila <- c(pila, x)
  }
  pila
}

ui <- fluidPage(
  titlePanel("Radar Doppler HB100: clasificación en tiempo real"),
  tabsetPanel(
    tabPanel("En vivo",
      br(), uiOutput("estado"), br(),
      fluidRow(
        column(5, h4("Probabilidades de la última ventana"), plotOutput("probs", height = "260px")),
        column(7, h4("Últimas 120 ventanas (1 ventana ≈ 1 s)"), plotOutput("linea", height = "260px"))
      ),
      h4("Eventos contados por la placa vs. marcados por ti"),
      tableOutput("contadores"),
      h4("Últimos eventos contados (velocidad radial: la componente hacia el sensor)"),
      tableOutput("eventos"),
      downloadButton("descargar", "Descargar registro de ventanas (CSV)")
    ),
    tabPanel("Resultados de la prueba",
      br(), uiOutput("aviso_res"),
      h4("Resumen por clase"), tableOutput("resumen"),
      h4("Matriz de confusión de eventos (filas = lo que pasó, columnas = lo que contó la placa)"), tableOutput("matriz")
    )
  )
)

server <- function(input, output, session) {
  ventanas <- reactivePoll(1000, session,
    checkFunc = function() {
      f <- archivo_reciente("^ventanas_.*\\.csv$")
      if (is.na(f)) "" else paste(f, file.mtime(f), file.size(f))
    },
    valueFunc = function() {
      f <- archivo_reciente("^ventanas_.*\\.csv$")
      d <- leer_seguro(f)
      if (!is.null(d) && nrow(d) > 0) d <- d[complete.cases(d[, c("id", "prob")]), ]
      list(f = f, d = d)
    })
  marcas <- reactivePoll(1000, session,
    checkFunc = function() {
      f <- hermano(archivo_reciente("^ventanas_.*\\.csv$"), "marcas")
      if (is.na(f) || !file.exists(f)) "" else paste(f, file.mtime(f), file.size(f))
    },
    valueFunc = function() marcas_validas(leer_seguro(hermano(archivo_reciente("^ventanas_.*\\.csv$"), "marcas"))))

  output$estado <- renderUI({
    invalidateLater(1000, session)
    d <- ventanas()$d
    if (is.null(d) || nrow(d) == 0)
      return(div(style = "font-size:22px;color:#a00", "Sin datos: ¿está corriendo registrar_campo.py?"))
    ult <- d[nrow(d), ]
    t <- as.POSIXct(ult$fecha_hora, format = "%Y-%m-%dT%H:%M:%OS")
    viejo <- !is.na(t) && as.numeric(difftime(Sys.time(), t, units = "secs")) > 5
    col <- if (ult$clase %in% names(COLORES)) COLORES[[ult$clase]] else "#333333"
    tagList(
      div(style = paste0("font-size:44px;font-weight:bold;color:", col), toupper(gsub("_", " ", ult$clase))),
      div(sprintf("probabilidad %.0f %%  |  desviación de la ventana %.1f cuentas  |  %s ms de cálculo por ventana",
                  100 * ult$prob, ult$desv, ult$ms)),
      if ("vel_kmh" %in% names(ult) && !is.na(ult$vel_kmh))
        div(style = paste0("font-size:30px;color:", col),
            sprintf("velocidad radial ≈ %.0f km/h  (%.0f Hz Doppler)", ult$vel_kmh, ult$f_dopp_hz)),
      if (viejo) div(style = "color:#a00", "Sin datos nuevos desde hace más de 5 s")
    )
  })

  output$probs <- renderPlot({
    d <- ventanas()$d
    req(d, nrow(d) > 0)
    ult <- d[nrow(d), ]
    p <- unlist(ult[grep("^p_", names(ult))])
    names(p) <- sub("^p_", "", names(p))
    barplot(p, col = COLORES[names(p)], ylim = c(0, 1), ylab = "probabilidad", las = 2, cex.names = 0.8)
  })

  output$linea <- renderPlot({
    d <- ventanas()$d
    req(d, nrow(d) > 0)
    d <- tail(d, 120)
    plot(seq_len(nrow(d)), d$prob, col = COLORES[d$clase], pch = 19, ylim = c(0, 1.05),
         xlab = "ventanas recientes", ylab = "probabilidad de la clase predicha")
    legend("bottomleft", legend = names(COLORES), col = COLORES, pch = 19, horiz = TRUE, cex = 0.8, bty = "n")
  })

  output$contadores <- renderTable({
    d <- ventanas()$d
    req(d, nrow(d) > 0)
    ult <- d[nrow(d), ]
    n <- unlist(ult[grep("^n_", names(ult))])
    nombres <- sub("^n_", "", names(n))
    mar <- marcas()
    marcado <- sapply(nombres, function(c) sum(mar == c))
    tab <- data.frame(clase = nombres, placa = as.integer(n), marcado = as.integer(marcado))
    tab <- tab[tab$clase != "ruido", ]
    tab$diferencia <- tab$placa - tab$marcado
    tab <- rbind(tab, data.frame(clase = "otro (no entrenado)", placa = NA, marcado = sum(mar == "otro"), diferencia = NA))
    tab
  }, digits = 0, na = "-")

  output$eventos <- renderTable({
    d <- ventanas()$d
    req(d, nrow(d) > 1)
    ncols <- grep("^n_", names(d))
    inc <- rowSums(sapply(ncols, function(j) c(0, diff(as.numeric(d[[j]])) > 0))) > 0
    ev <- d[inc, , drop = FALSE]
    if (nrow(ev) == 0) return(data.frame(mensaje = "Todavía no hay eventos"))
    ev <- tail(ev, 10)
    out <- data.frame(hora = substr(ev$fecha_hora, 12, 19), clase = ev$clase, prob = round(ev$prob, 2))
    if ("vel_kmh" %in% names(ev)) out$velocidad_kmh <- ev$vel_kmh
    out[nrow(out):1, ]
  }, na = "-")

  res_actual <- reactivePoll(2000, session,
    checkFunc = function() {
      f <- hermano(archivo_reciente("^ventanas_.*\\.csv$"), "resumen")
      if (is.na(f) || !file.exists(f)) "" else paste(f, file.mtime(f))
    },
    valueFunc = function() {
      f <- hermano(archivo_reciente("^ventanas_.*\\.csv$"), "resumen")
      list(resumen = leer_seguro(f), matriz = leer_seguro(sub("resumen_", "matriz_", f)))
    })
  output$aviso_res <- renderUI({
    if (is.null(res_actual()$resumen))
      div(style = "color:#a60", "Los resultados aparecen al terminar la prueba (tecla q en registrar_campo.py).")
  })
  output$resumen <- renderTable(res_actual()$resumen, na = "-")
  output$matriz <- renderTable(res_actual()$matriz, na = "-")

  output$descargar <- downloadHandler(
    filename = function() basename(ventanas()$f),
    content = function(file) file.copy(ventanas()$f, file))
}

shinyApp(ui, server)
