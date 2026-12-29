"""
Interfaz web (Gradio) del evaluador de ideas de emprendimiento.

Uso:
    python app.py            # abre la página en http://127.0.0.1:7860
    python app.py --share    # además genera un enlace público temporal
"""
import sys

import gradio as gr
import pandas as pd

import evaluador as ev

COLUMNAS_SIMULADOR = ['Escenario', 'Viabilidad (%)', 'Cambio (pts)',
                      'Utilidad mensual (USD)', 'Cambio utilidad (USD)', 'Recuperación (meses)']

TEXTO_LIMITES = """
### Cómo usar esta herramienta
Completa los datos de tu idea y pulsa **Evaluar**. La *viabilidad* se calcula como 100 % menos la probabilidad de incumplimiento
estimada por un modelo entrenado con préstamos a pequeños negocios de EE. UU. (hasta 2010).

### Qué debes tener en cuenta
- Es una **estimación de apoyo a la decisión**, no una garantía de éxito ni una medida de rentabilidad.
- El resultado del modelo depende mucho del **plazo** ingresado y no considera el precio, los costos ni la demanda: para eso sirve el análisis financiero.
- Los umbrales del semáforo se pueden ajustar según qué tan exigente quieras ser.
- No reemplaza el criterio humano ni la asesoría profesional.
"""


def formato_resultado(d):
    """Convierte el diagnóstico en un texto con formato para mostrar en la página."""
    idea, fin = d['idea'], d['finanzas']
    lineas = [
        '## Resultado',
        f"### Viabilidad del modelo: {idea['viabilidad']:.1%} · Nivel {ev.ICONOS[d['nivel_modelo']]} {d['nivel_modelo']}",
        f"### Estado financiero: {ev.ICONOS[d['estado_financiero']]} {d['estado_financiero']}",
        '',
        f"- **Margen por unidad:** {fin['margen_unidad']:.2f} USD ({fin['margen_pct']:.0%} del precio)",
    ]
    if fin['punto_equilibrio_unidades'] is not None:
        lineas.append(f"- **Punto de equilibrio:** {fin['punto_equilibrio_unidades']:.0f} unidades al mes ({fin['punto_equilibrio_dinero']:.2f} USD al mes)")
    lineas.append(f"- **Utilidad mensual estimada:** {fin['utilidad_mensual']:.2f} USD")
    if fin['meses_recuperacion'] is not None:
        lineas.append(f"- **Recuperación de la inversión:** {fin['meses_recuperacion']:.1f} meses")
    avisos = idea['avisos'] + fin['alertas']
    if avisos:
        lineas += ['', '**Avisos y alertas:**'] + [f'- {a}' for a in avisos]
    lineas += ['', f"> {d['mensaje']}"]
    return '\n'.join(lineas)


def evaluar_formulario(sector, tipo, zona, franquicia, empleados, nuevos, mantenidos, monto, plazo,
                       precio, costo, ventas, fijos, inversion, umbral_alta, umbral_media):
    """Función que ejecuta la página al pulsar «Evaluar»."""
    vacia = pd.DataFrame(columns=COLUMNAS_SIMULADOR)
    if umbral_media >= umbral_alta:
        return '### ⚠️ Revisa el semáforo\nEl umbral del nivel Media debe ser menor que el del nivel Alta.', vacia

    datos_idea = {'sector': sector, 'tipo_negocio': tipo, 'zona': zona, 'franquicia': bool(franquicia),
                  'empleados': empleados, 'empleos_nuevos': nuevos, 'empleos_mantenidos': mantenidos,
                  'monto': monto, 'plazo_meses': plazo}
    datos_fin = {'precio_venta': precio, 'costo_unitario': costo, 'ventas_mensuales': ventas,
                 'gastos_fijos': fijos, 'inversion_inicial': inversion}

    d = ev.diagnostico(datos_idea, datos_fin, umbral_alta / 100, umbral_media / 100)
    if not d['ok']:
        return '### ⚠️ Revisa los datos\n' + '\n'.join(f'- {e}' for e in d['errores']), vacia

    sim = ev.simular(datos_idea, datos_fin)
    return formato_resultado(d), sim['tabla']


def construir_interfaz():
    with gr.Blocks(title='Evaluador de ideas de emprendimiento') as demo:
        gr.Markdown('# Evaluador de ideas de emprendimiento\n'
                    'Estima la viabilidad de tu idea con IA y revisa si tus números ganan dinero. '
                    'Es una herramienta de apoyo: no garantiza el éxito del negocio.')
        with gr.Tabs():
            with gr.Tab('Evaluar una idea'):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown('### Datos de la idea')
                        sector = gr.Dropdown(choices=list(ev.SECTORES_ES), value='Comercio al por menor', label='Sector del negocio')
                        tipo = gr.Radio(['Nuevo', 'Existente'], value='Nuevo', label='¿El negocio es nuevo o ya existe?')
                        zona = gr.Radio(['Urbana', 'Rural'], value='Urbana', label='Zona')
                        franquicia = gr.Checkbox(value=False, label='Es una franquicia')
                        empleados = gr.Number(value=2, precision=0, label='Empleados actuales')
                        nuevos = gr.Number(value=3, precision=0, label='Empleos nuevos que creará')
                        mantenidos = gr.Number(value=0, precision=0, label='Empleos existentes que mantendrá')
                        monto = gr.Number(value=15000, label='Monto a invertir o financiar (USD)')
                        plazo = gr.Number(value=60, precision=0, label='Plazo (meses)')
                    with gr.Column():
                        gr.Markdown('### Datos financieros (por mes)')
                        precio = gr.Number(value=1.00, label='Precio de venta por unidad (USD)')
                        costo = gr.Number(value=0.40, label='Costo por unidad (USD)')
                        ventas = gr.Number(value=1500, label='Ventas esperadas por mes (unidades)')
                        fijos = gr.Number(value=300, label='Gastos fijos mensuales (USD)')
                        inversion = gr.Number(value=2000, label='Inversión inicial (USD)')
                with gr.Accordion('Ajustar el semáforo', open=False):
                    gr.Markdown('Define desde qué viabilidad se considera nivel Alta o Media. Por debajo de Media, el nivel es Baja.')
                    umbral_alta = gr.Slider(0, 100, value=80, step=1, label='Viabilidad mínima para nivel Alta (%)')
                    umbral_media = gr.Slider(0, 100, value=60, step=1, label='Viabilidad mínima para nivel Media (%)')
                boton = gr.Button('Evaluar', variant='primary')
                resultado = gr.Markdown()
                tabla = gr.Dataframe(label='¿Qué pasaría si…? (simulador)', interactive=False)
            with gr.Tab('Qué factores pesan más'):
                gr.Markdown('Variables que más usa el modelo para estimar la viabilidad. '
                            'Muestran cuánto se usa cada una, no si aumenta o reduce el riesgo.')
                gr.Plot(value=ev.grafico_factores())
            with gr.Tab('Sobre la herramienta'):
                gr.Markdown(TEXTO_LIMITES)

        boton.click(evaluar_formulario,
                    inputs=[sector, tipo, zona, franquicia, empleados, nuevos, mantenidos, monto, plazo,
                            precio, costo, ventas, fijos, inversion, umbral_alta, umbral_media],
                    outputs=[resultado, tabla])
    return demo


if __name__ == '__main__':
    ev.obtener_modelo()          # entrena o carga el modelo antes de abrir la página
    construir_interfaz().launch(share='--share' in sys.argv)
