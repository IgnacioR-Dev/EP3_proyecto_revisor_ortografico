"""
costo mensual en papel de SageMaker (tiempo real vs serverless) frente a Docker local.

Los PRECIOS cambian por region y por fecha: sacalos de la calculadora de precios de AWS (calculator.aws, no pide
cuenta) o de la pagina de precios de SageMaker, y pasalos como argumentos. El script NO trae precios escritos a
proposito: asi cada numero de tu informe tiene una fuente que puedes citar.

Ejemplo (los numeros son SOLO para mostrar el formato, reemplazalos por los de la calculadora):
  python scripts/calcular_costos.py --solicitudes-mes 30000 --segundos-por-solicitud 1.0 ^
         --precio-hora-instancia 0.10 --instancias 1 --memoria-gb 2 --precio-gb-segundo 0.00002 ^
         --precio-gb-datos 0.016 --kb-por-solicitud 500 --costo-local-mes 0

Que calcula:
  Tiempo real : precio_hora x 730 horas x instancias            (se paga por tener el endpoint ENCENDIDO, haya o no trafico)
                + datos procesados (GB) x precio por GB
  Serverless  : solicitudes x segundos x memoria_GB x precio_GB_segundo  (se paga SOLO por el tiempo de computo usado)
                + datos procesados (GB) x precio por GB
  Docker local: el costo que tu declares (por ejemplo, la parte de la luz del PC o 0 si ya lo tienes)
Tambien calcula el punto de equilibrio: desde cuantas solicitudes al mes conviene mas el tiempo real que serverless.
"""
import argparse

HORAS_MES = 730


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solicitudes-mes", type=float, required=True, help="supuesto de uso: imagenes revisadas por mes")
    ap.add_argument("--segundos-por-solicitud", type=float, required=True, help="duracion del OCR + modelo (miden en la prueba de carga)")
    ap.add_argument("--precio-hora-instancia", type=float, required=True, help="USD por hora de la instancia de tiempo real elegida")
    ap.add_argument("--instancias", type=int, default=1)
    ap.add_argument("--memoria-gb", type=float, required=True, help="memoria configurada del endpoint serverless (GB)")
    ap.add_argument("--precio-gb-segundo", type=float, required=True, help="USD por GB-segundo de computo serverless")
    ap.add_argument("--precio-gb-datos", type=float, default=0.0, help="USD por GB de datos que entran y salen del endpoint")
    ap.add_argument("--kb-por-solicitud", type=float, default=500, help="tamano promedio de imagen + respuesta")
    ap.add_argument("--costo-local-mes", type=float, default=0.0, help="USD por mes de correr Docker en tu PC (supuesto)")
    a = ap.parse_args()

    gb_datos = a.solicitudes_mes * a.kb_por_solicitud / 1024 / 1024
    datos = gb_datos * a.precio_gb_datos
    tiempo_real = a.precio_hora_instancia * HORAS_MES * a.instancias + datos
    gb_seg = a.solicitudes_mes * a.segundos_por_solicitud * a.memoria_gb
    serverless = gb_seg * a.precio_gb_segundo + datos
    por_solicitud_sl = (a.segundos_por_solicitud * a.memoria_gb * a.precio_gb_segundo
                        + a.kb_por_solicitud / 1024 / 1024 * a.precio_gb_datos)
    equilibrio = (a.precio_hora_instancia * HORAS_MES * a.instancias) / por_solicitud_sl if por_solicitud_sl else float("inf")
    capacidad = a.instancias * 3600 / a.segundos_por_solicitud * HORAS_MES  # solicitudes/mes si la instancia atiende de a una

    print(f"Supuestos: {a.solicitudes_mes:,.0f} solicitudes/mes, {a.segundos_por_solicitud:g} s por solicitud, "
          f"{a.kb_por_solicitud:g} KB por solicitud ({gb_datos:.2f} GB de datos al mes)\n")
    print(f"{'Opcion':32} {'USD / mes':>12}")
    print(f"{'SageMaker tiempo real (' + str(a.instancias) + ' inst.)':32} {tiempo_real:>12,.2f}")
    print(f"{'SageMaker serverless (' + f'{a.memoria_gb:g}' + ' GB)':32} {serverless:>12,.2f}")
    print(f"{'Docker local':32} {a.costo_local_mes:>12,.2f}")
    print(f"\nPunto de equilibrio tiempo real vs serverless: {equilibrio:,.0f} solicitudes/mes "
          f"(con menos trafico conviene serverless; con mas, tiempo real).")
    print(f"Capacidad maxima de la(s) instancia(s) si atiende de a una solicitud: {capacidad:,.0f} solicitudes/mes "
          f"(si tu demanda la supera, necesitas mas instancias o auto-scaling).")


if __name__ == "__main__":
    main()
