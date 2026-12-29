# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
registrar_campo.py - Lee la ESP32-S3 (firmware radar_clasificador.ino) por USB y:
  1) guarda TODAS las ventanas clasificadas en campo/ventanas_<sesion>_<fecha>.csv
  2) guarda tus marcas de lo que realmente paso en campo/marcas_<sesion>_<fecha>.csv
  3) alimenta la app de Shiny (que lee esos mismos archivos en tiempo real)
  4) al terminar, compara placa contra marcas (evaluar_campo.py) y guarda eventos, matriz y resumen.

IMPORTANTE: corre en una terminal (Anaconda Prompt) dentro de la carpeta radar_hb100, NO en Spyder:
      python registrar_campo.py
Necesita:  pip install pyserial pandas numpy      Cierra el Monitor Serie de Arduino antes (ocupa el puerto).

Teclas (sin Enter), cuando pase algo frente al sensor pulsa lo que REALMENTE paso:
   a = automovil     p = persona caminando     c = persona corriendo
   o = otro (moto, bici, animal...)            z = deshacer la ultima marca        q = terminar
"""
import datetime
import json
import os
import sys
import time

# ------------------- EDITA AQUI -------------------
PUERTO = "COM5"
SESION = "c01_automovil"
LUGAR = "calle"
NOTAS = ""
ANGULO_MAX_DEG = 15        # el objeto viene hacia el sensor con un angulo de unos 15 grados como maximo
DISTANCIA_PASO_M = "1-4"   # distancia a la que pasan
CARPETA = "campo"
# --------------------------------------------------

TECLAS = {"a": "automovil", "p": "persona", "c": "persona_corriendo", "o": "otro"}


def ahora():
    return datetime.datetime.now().isoformat(timespec="milliseconds")


def leer_tecla():
    try:
        import msvcrt
        return msvcrt.getwch() if msvcrt.kbhit() else None
    except ImportError:
        import select
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.readline().strip()[:1]
        return None


def abrir(puerto):
    import serial
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = puerto, 115200, 0.2
    ser.dtr = False      # evita reiniciar la placa al abrir el puerto
    ser.rts = False
    ser.open()
    return ser


class Registro:
    def __init__(self, carpeta, sesion):
        os.makedirs(carpeta, exist_ok=True)
        sufijo = f"{sesion}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
        self.ruta_v = os.path.join(carpeta, f"ventanas_{sufijo}.csv")
        self.ruta_m = os.path.join(carpeta, f"marcas_{sufijo}.csv")
        self.fv = open(self.ruta_v, "w", encoding="utf-8", newline="")
        self.fm = open(self.ruta_m, "w", encoding="utf-8", newline="")
        self.fm.write("fecha_hora,clase_real\n"); self.fm.flush()
        self.cols = None
        self.marcas = {c: 0 for c in list(TECLAS.values())}
        self.pila = []
        json.dump({"sesion": sesion, "lugar": LUGAR, "notas": NOTAS, "angulo_max_deg": ANGULO_MAX_DEG,
                   "distancia_paso_m": DISTANCIA_PASO_M, "inicio": ahora()},
                  open(os.path.join(carpeta, f"metadata_{sufijo}.json"), "w"), indent=1)

    @staticmethod
    def _cabecera_por_defecto(n):
        try:
            clases = json.load(open("clases.json"))
        except Exception:
            clases = ["automovil", "persona", "persona_corriendo", "ruido"]
        base = ["id", "t_us", "clase", "prob"] + ["p_" + c for c in clases] + ["desv", "ms"]
        cont = ["n_" + c for c in clases]
        con_vel = base + ["f_dopp_hz", "vel_kmh", "contraste_db"] + cont     # firmware con velocidad
        return con_vel if n == len(con_vel) else base + cont                # firmware anterior

    def linea(self, txt):
        """Procesa una linea de la placa. Devuelve un texto para mostrar, o None."""
        if txt.startswith("id,"):
            if self.cols is None:
                self.cols = txt.split(",")
                self.fv.write("fecha_hora," + txt + "\n"); self.fv.flush()
            return None
        if txt.startswith(("ERROR", "AVISO")):
            return txt
        partes = txt.split(",")
        if self.cols is None:                # la placa imprime el encabezado solo al arrancar: si no lo vimos, lo armamos
            cols = self._cabecera_por_defecto(len(partes))
            if len(partes) != len(cols):
                return None
            self.cols = cols
            self.fv.write("fecha_hora," + ",".join(cols) + "\n"); self.fv.flush()
        if len(partes) != len(self.cols):
            return None                      # linea cortada o basura: se ignora
        self.fv.write(ahora() + "," + txt + "\n"); self.fv.flush()
        d = dict(zip(self.cols, partes))
        cont = " ".join(f"{c[2:8]}={d[c]}" for c in self.cols if c.startswith("n_"))
        vel = f" | {d['vel_kmh']} km/h (radial)" if d.get("vel_kmh", "NA") != "NA" else ""
        return f"id {d['id']:>5} | {d['clase']:<18} {float(d['prob']):.2f}{vel} | desv {d['desv']:>6} | {d['ms']} ms | placa: {cont}"

    def marcar(self, tecla):
        if tecla == "z":
            if self.pila:
                self.marcas[self.pila.pop()] -= 1
                self.fm.write(f"{ahora()},DESHACER\n"); self.fm.flush()
                return "marca anterior deshecha"
            return "no hay marcas que deshacer"
        clase = TECLAS.get(tecla)
        if clase is None:
            return None
        self.marcas[clase] += 1
        self.pila.append(clase)
        self.fm.write(f"{ahora()},{clase}\n"); self.fm.flush()
        return "MARCA: " + clase + " | marcas: " + " ".join(f"{k[:6]}={v}" for k, v in self.marcas.items())

    def cerrar(self):
        self.fv.close(); self.fm.close()


def bucle(ser, reg, leer_tecla=leer_tecla):
    print("Teclas" + __doc__.split("Teclas")[1] if "Teclas" in __doc__ else "")
    print(f"Registrando en {reg.ruta_v}\n")
    while True:
        t = leer_tecla()
        if t == "q":
            break
        if t:
            msg = reg.marcar(t.lower())
            if msg:
                print("  >>>", msg)
        raw = ser.readline()
        if raw:
            msg = reg.linea(raw.decode("utf-8", errors="ignore").strip())
            if msg:
                print(msg)


def main():
    ser = abrir(PUERTO)
    reg = Registro(CARPETA, SESION)
    try:
        bucle(ser, reg)
    except KeyboardInterrupt:
        pass
    finally:
        ser.close(); reg.cerrar()
    print("\nPrueba terminada. Evaluando...")
    try:
        from evaluar_campo import evaluar
        for nombre, (ev, cm, resumen) in evaluar(reg.ruta_v).items():
            print(f"\n##### Regla: {nombre} #####")
            print("Matriz de confusion de EVENTOS (filas = lo que paso, columnas = lo que conto la placa):")
            print(cm); print("\nResumen por clase:"); print(resumen.to_string(index=False))
    except Exception as e:
        print("No pude evaluar:", e, "| puedes correr: python evaluar_campo.py", reg.ruta_v)


if __name__ == "__main__":
    main()
