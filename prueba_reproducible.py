"""
Caso de prueba reproducible (caso 1 del informe: venta de galletas) y caso de datos inválidos.

Uso:  python prueba_reproducible.py
Comprueba los resultados financieros, que se pueden calcular a mano, y muestra la viabilidad
del modelo, que debe ser cercana a 95,7 % con las versiones de librerías de requirements.txt.
"""
import evaluador as ev

IDEA = {'sector': 'Comercio al por menor', 'tipo_negocio': 'Nuevo', 'zona': 'Urbana', 'franquicia': False,
        'empleados': 2, 'empleos_nuevos': 3, 'empleos_mantenidos': 0, 'monto': 15000, 'plazo_meses': 60}
FINANZAS = {'precio_venta': 1.00, 'costo_unitario': 0.40, 'ventas_mensuales': 1500,
            'gastos_fijos': 300, 'inversion_inicial': 2000}


def comprobar(condicion, descripcion):
    print(('  [OK]  ' if condicion else '  [FALLA] ') + descripcion)
    return bool(condicion)


if __name__ == '__main__':
    todo = True
    print('Caso 1: ejemplo de galletas')
    d = ev.diagnostico(IDEA, FINANZAS)
    fin = d['finanzas']
    todo &= comprobar(d['ok'], 'el diagnóstico se calcula sin errores')
    todo &= comprobar(abs(fin['margen_unidad'] - 0.60) < 1e-9, 'margen por unidad = 0,60 USD')
    todo &= comprobar(round(fin['punto_equilibrio_unidades']) == 500, 'punto de equilibrio = 500 unidades al mes')
    todo &= comprobar(abs(fin['utilidad_mensual'] - 600) < 1e-9, 'utilidad mensual = 600 USD')
    todo &= comprobar(round(fin['meses_recuperacion'], 1) == 3.3, 'recuperación de la inversión = 3,3 meses')
    todo &= comprobar(d['estado_financiero'] == 'Rentable', 'estado financiero = Rentable')
    todo &= comprobar(d['idea']['avisos'] == [], 'el modelo no emite avisos')
    print(f"  Viabilidad del modelo: {d['idea']['viabilidad']:.1%} (esperada: cercana a 95,7 %) "
          f"-> nivel {d['nivel_modelo']}")

    print('Caso 3: datos inválidos (monto vacío y plazo de 0 meses)')
    r = ev.evaluar_idea(dict(IDEA, monto=None, plazo_meses=0))
    todo &= comprobar(r['ok'] is False and len(r['errores']) == 2, 'la función rechaza los datos y devuelve 2 errores')

    print('\nResultado:', 'TODAS LAS COMPROBACIONES PASARON' if todo else 'HAY COMPROBACIONES FALLIDAS')
    raise SystemExit(0 if todo else 1)
