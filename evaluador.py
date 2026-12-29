"""
Evaluador de ideas de emprendimiento: lógica del prototipo.

Versión derivada del notebook «SBA Loan Approval Analysis» de Kevin Miller (Kaggle, Apache 2.0),
modificada por el Equipo 12 para el proyecto integrador. Este módulo reúne:
  1. La preparación de los datos y el entrenamiento del modelo (XGBoost).
  2. La validación de los datos que ingresa la persona usuaria.
  3. La evaluación de una idea nueva (viabilidad = 1 - probabilidad de incumplimiento).
  4. La calculadora financiera, el semáforo, el diagnóstico combinado y el simulador.
  5. El gráfico de los factores que más pesan en el modelo.
"""
from numbers import Real
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')  # permite generar gráficos sin pantalla
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RAIZ = Path(__file__).resolve().parent
RUTA_MODELO = RAIZ / 'modelo' / 'modelo.joblib'
NOMBRES_DATOS = ('SBAnational.csv.zip', 'SBAnational.csv')

# ---------------------------------------------------------------------------
# Parámetros del prototipo
# ---------------------------------------------------------------------------
UMBRAL_ALTA = 0.80          # viabilidad desde la cual el nivel es Alta
UMBRAL_MEDIA = 0.60         # viabilidad desde la cual el nivel es Media
MARGEN_MINIMO = 0.20        # margen por unidad por debajo del 20 % se considera bajo
RECUPERACION_MAXIMA = 36    # recuperar la inversión en más de 36 meses se considera lento

ICONOS = {'Alta': '🟢', 'Media': '🟡', 'Baja': '🔴',
          'Rentable': '🟢', 'Ajustado': '🟡', 'Pérdida': '🔴'}

SECTORES_ES = {
    'Agricultura, silvicultura, pesca y caza': 'Ag/For/Fish/Hunt',
    'Minería, canteras y petróleo/gas': 'Min/Quar/Oil_Gas_ext',
    'Servicios públicos (electricidad, agua, gas)': 'Utilities',
    'Construcción': 'Construction',
    'Manufactura y producción (alimentos, ropa, productos en general)': 'Manufacturing',
    'Comercio al por mayor': 'Wholesale_trade',
    'Comercio al por menor': 'Retail_trade',
    'Transporte y almacenamiento': 'Trans/Ware',
    'Información y medios': 'Information',
    'Finanzas y seguros': 'Finance/Insurance',
    'Bienes raíces y alquiler': 'RE/Rental/Lease',
    'Servicios profesionales, científicos y técnicos': 'Prof/Science/Tech',
    'Gestión de empresas': 'Mgmt_comp',
    'Servicios administrativos y de apoyo': 'Admin_sup/Waste_Mgmt_Rem',
    'Educación': 'Educational',
    'Salud y asistencia social': 'Healthcare/Social_assist',
    'Arte, entretenimiento y recreación': 'Arts/Entertain/Rec',
    'Alojamiento y servicios de comida': 'Accom/Food_serv',
    'Otros servicios': 'Other_no_pub',
    'Administración pública': 'Public_Admin',
}
SECTORES_INV = {codigo: nombre for nombre, codigo in SECTORES_ES.items()}

COLUMNAS_BASE = ['NoEmp', 'CreateJob', 'RetainedJob', 'GrAppv', 'Term', 'NewBusiness', 'IsFranchise']

# ---------------------------------------------------------------------------
# 1. Datos y modelo
# ---------------------------------------------------------------------------
def buscar_datos():
    """Busca el archivo de la SBA en la carpeta data/ y avisa cómo conseguirlo si falta."""
    for nombre in NOMBRES_DATOS:
        ruta = RAIZ / 'data' / nombre
        if ruta.exists():
            return ruta
    raise FileNotFoundError(
        'No se encontró SBAnational.csv.zip (ni SBAnational.csv) en la carpeta data/. '
        'Descárgalo de Kaggle ("Should This Loan be Approved or Denied?") y colócalo allí. '
        'Ver el README.')


def preparar_datos(ruta):
    """Limpia el conjunto de datos de la SBA igual que el notebook del proyecto."""
    d = pd.read_csv(ruta, low_memory=False)
    d.dropna(subset=['Name', 'City', 'State', 'BankState', 'NewExist', 'RevLineCr',
                     'LowDoc', 'DisbursementDate', 'MIS_Status'], inplace=True)

    for c in ['DisbursementGross', 'BalanceGross', 'ChgOffPrinGr', 'GrAppv', 'SBA_Appv']:
        d[c] = (d[c].astype(str).str.strip()
                .str.replace('$', '', regex=False).str.replace(',', '', regex=False))
    d['ApprovalFY'] = d['ApprovalFY'].astype(str).str.replace('A', '', regex=False).astype('int64')
    d = d.astype({'Zip': 'str', 'NewExist': 'int64', 'UrbanRural': 'str', 'DisbursementGross': 'float',
                  'BalanceGross': 'float', 'ChgOffPrinGr': 'float', 'GrAppv': 'float', 'SBA_Appv': 'float'})

    sectores_naics = {'11': 'Ag/For/Fish/Hunt', '21': 'Min/Quar/Oil_Gas_ext', '22': 'Utilities',
                      '23': 'Construction', '31': 'Manufacturing', '32': 'Manufacturing',
                      '33': 'Manufacturing', '42': 'Wholesale_trade', '44': 'Retail_trade',
                      '45': 'Retail_trade', '48': 'Trans/Ware', '49': 'Trans/Ware',
                      '51': 'Information', '52': 'Finance/Insurance', '53': 'RE/Rental/Lease',
                      '54': 'Prof/Science/Tech', '55': 'Mgmt_comp',
                      '56': 'Admin_sup/Waste_Mgmt_Rem', '61': 'Educational',
                      '62': 'Healthcare/Social_assist', '71': 'Arts/Entertain/Rec',
                      '72': 'Accom/Food_serv', '81': 'Other_no_pub', '92': 'Public_Admin'}
    d['Industry'] = d['NAICS'].astype('str').apply(lambda x: x[:2]).map(sectores_naics)
    d.dropna(subset=['Industry'], inplace=True)

    d['IsFranchise'] = (d['FranchiseCode'] > 1).astype(int)
    d = d[d['NewExist'].isin([1, 2])]
    d['NewBusiness'] = (d['NewExist'] == 2).astype(int)
    d = d[d['RevLineCr'].isin(['Y', 'N']) & d['LowDoc'].isin(['Y', 'N'])]
    d['Default'] = np.where(d['MIS_Status'] == 'P I F', 0, 1)

    d['ApprovalDate'] = pd.to_datetime(d['ApprovalDate'], format='%d-%b-%y')
    d['DisbursementDate'] = pd.to_datetime(d['DisbursementDate'], format='%d-%b-%y')
    d['DaysToDisbursement'] = (d['DisbursementDate'] - d['ApprovalDate']).dt.days
    d['DisbursementFY'] = d['DisbursementDate'].dt.year
    d = d[d['DisbursementFY'] <= 2010]
    d = d[d['DaysToDisbursement'] >= 0]

    # Se quitan las columnas que no se usan antes del último dropna: ChgOffDate está vacía
    # en todos los préstamos pagados y, si se dejara, se descartarían esos préstamos.
    d = d.drop(columns=['LoanNr_ChkDgt', 'Name', 'City', 'Zip', 'Bank', 'NAICS', 'ApprovalDate',
                        'NewExist', 'FranchiseCode', 'ChgOffDate', 'DisbursementDate',
                        'BalanceGross', 'ChgOffPrinGr', 'SBA_Appv', 'MIS_Status'])
    return d.dropna()


def entrenar_modelo(ruta):
    """Entrena el XGBoost con las variables que conoce una persona emprendedora."""
    d = preparar_datos(ruta)
    d = d[d['UrbanRural'] != '0']          # se quitan los préstamos con zona «no definida»
    dummies = pd.get_dummies(d[['UrbanRural', 'Industry']], dtype=bool)
    X = pd.concat([d[COLUMNAS_BASE], dummies[['UrbanRural_1', 'UrbanRural_2']],
                   dummies[[c for c in dummies.columns if c.startswith('Industry_')]]], axis=1)
    y = d['Default']

    escalador = StandardScaler()
    X_esc = escalador.fit_transform(X)
    X_ent, X_val, y_ent, y_val = train_test_split(X_esc, y, test_size=0.25, random_state=2, stratify=y)

    modelo = XGBClassifier(random_state=2).fit(X_ent, y_ent)
    informe = classification_report(y_val, modelo.predict(X_val), digits=3)
    print('Reporte de validación del modelo recién entrenado:\n' + informe)
    return {'modelo': modelo, 'escalador': escalador, 'columnas': list(X.columns), 'informe': informe}


_estado = {}

def obtener_modelo():
    """Carga el modelo guardado; si no existe, lo entrena (tarda unos minutos) y lo guarda."""
    if not _estado:
        if RUTA_MODELO.exists():
            _estado.update(joblib.load(RUTA_MODELO))
        else:
            print('Entrenando el modelo por primera vez (puede tardar unos minutos)...')
            _estado.update(entrenar_modelo(buscar_datos()))
            RUTA_MODELO.parent.mkdir(exist_ok=True)
            joblib.dump(dict(_estado), RUTA_MODELO)
    return _estado

# ---------------------------------------------------------------------------
# 2. Validación de los datos de la idea
# ---------------------------------------------------------------------------
def validar_entrada(datos):
    """Devuelve (errores, avisos). Con errores no se debe evaluar la idea."""
    errores, avisos = [], []

    if datos.get('sector') not in SECTORES_ES:
        errores.append('Elige un sector de la lista.')
    if datos.get('tipo_negocio') not in ('Nuevo', 'Existente'):
        errores.append('Indica si el negocio es Nuevo o Existente.')
    if datos.get('zona') not in ('Urbana', 'Rural'):
        errores.append('Indica si la zona es Urbana o Rural.')
    if not isinstance(datos.get('franquicia'), bool):
        errores.append('Indica si es franquicia (Sí o No).')

    numericos = {
        'empleados': 'empleados actuales',
        'empleos_nuevos': 'empleos nuevos a crear',
        'empleos_mantenidos': 'empleos existentes que se mantendrán',
        'monto': 'monto a invertir o financiar',
        'plazo_meses': 'plazo en meses',
    }
    valores = {}
    for campo, nombre in numericos.items():
        v = datos.get(campo)
        if isinstance(v, bool) or not isinstance(v, Real) or v != v:
            errores.append(f'Ingresa un número válido en {nombre}.')
            continue
        valores[campo] = v
        if campo in ('empleados', 'empleos_nuevos', 'empleos_mantenidos') and v < 0:
            errores.append(f'Los {nombre} no pueden ser negativos.')
        if campo == 'monto' and v <= 0:
            errores.append('El monto debe ser mayor que cero.')
        if campo == 'plazo_meses' and v <= 0:
            errores.append('El plazo debe ser mayor que cero.')
        if campo == 'plazo_meses' and v > 600:
            errores.append('El plazo no puede superar 600 meses (50 años).')

    if not errores:
        if valores['monto'] < 5000 or valores['monto'] > 1300000:
            avisos.append('El monto está fuera del rango más común de los datos de entrenamiento (5.000 a 1.300.000 USD); el resultado es menos confiable.')
        if valores['plazo_meses'] < 3 or valores['plazo_meses'] > 300:
            avisos.append('El plazo está fuera del rango más común de los datos de entrenamiento (3 a 300 meses); el resultado es menos confiable.')
        if valores['empleos_mantenidos'] > valores['empleados']:
            avisos.append('Los empleos que se mantendrán superan a los empleados actuales; revisa si los datos son correctos.')
    return errores, avisos

# ---------------------------------------------------------------------------
# 3. Evaluación de una idea nueva con el modelo
# ---------------------------------------------------------------------------
def evaluar_idea(datos):
    """Evalúa una idea de emprendimiento. Devuelve un diccionario con el resultado."""
    errores, avisos = validar_entrada(datos)
    if errores:
        return {'ok': False, 'errores': errores}

    estado = obtener_modelo()
    columnas = estado['columnas']
    fila = pd.DataFrame(0.0, index=[0], columns=columnas)
    fila['NoEmp'] = datos['empleados']
    fila['CreateJob'] = datos['empleos_nuevos']
    fila['RetainedJob'] = datos['empleos_mantenidos']
    fila['GrAppv'] = datos['monto']
    fila['Term'] = datos['plazo_meses']
    fila['NewBusiness'] = 1 if datos['tipo_negocio'] == 'Nuevo' else 0
    fila['IsFranchise'] = 1 if datos['franquicia'] else 0
    fila['Industry_' + SECTORES_ES[datos['sector']]] = 1
    fila['UrbanRural_1' if datos['zona'] == 'Urbana' else 'UrbanRural_2'] = 1

    riesgo = float(estado['modelo'].predict_proba(estado['escalador'].transform(fila))[0, 1])
    return {'ok': True, 'riesgo': riesgo, 'viabilidad': 1 - riesgo, 'avisos': avisos}

# ---------------------------------------------------------------------------
# 4. Calculadora financiera
# ---------------------------------------------------------------------------
def validar_finanzas(datos):
    """Devuelve la lista de errores de los datos financieros."""
    campos = {
        'precio_venta': 'precio de venta por unidad',
        'costo_unitario': 'costo por unidad',
        'ventas_mensuales': 'ventas esperadas por mes (unidades)',
        'gastos_fijos': 'gastos fijos mensuales',
        'inversion_inicial': 'inversión inicial',
    }
    errores = []
    for campo, nombre in campos.items():
        v = datos.get(campo)
        if isinstance(v, bool) or not isinstance(v, Real) or v != v:
            errores.append(f'Ingresa un número válido en {nombre}.')
        elif campo == 'precio_venta' and v <= 0:
            errores.append('El precio de venta debe ser mayor que cero.')
        elif campo != 'precio_venta' and v < 0:
            errores.append(f'El valor de {nombre} no puede ser negativo.')
    return errores


def calcular_finanzas(datos):
    """Calcula margen, punto de equilibrio, utilidad y recuperación de la inversión."""
    errores = validar_finanzas(datos)
    if errores:
        return {'ok': False, 'errores': errores}

    precio, costo = datos['precio_venta'], datos['costo_unitario']
    ventas, fijos, inversion = datos['ventas_mensuales'], datos['gastos_fijos'], datos['inversion_inicial']

    margen_unidad = precio - costo
    margen_pct = margen_unidad / precio
    utilidad_mensual = ventas * margen_unidad - fijos
    alertas = []

    if margen_unidad > 0:
        pe_unidades = fijos / margen_unidad
        pe_dinero = pe_unidades * precio
    else:
        pe_unidades = pe_dinero = None
        alertas.append('El costo por unidad es igual o mayor que el precio: se pierde dinero con cada venta y no existe punto de equilibrio.')

    if utilidad_mensual > 0:
        meses_recuperacion = inversion / utilidad_mensual
    else:
        meses_recuperacion = None
        if margen_unidad > 0:
            alertas.append('Con las ventas esperadas no se cubren los gastos fijos: hay pérdida mensual y la inversión no se recupera.')

    if 0 < margen_pct < MARGEN_MINIMO:
        alertas.append(f'El margen por unidad es bajo (menor al {MARGEN_MINIMO:.0%} del precio).')
    if meses_recuperacion is not None and meses_recuperacion > RECUPERACION_MAXIMA:
        alertas.append(f'La inversión tardaría más de {RECUPERACION_MAXIMA} meses en recuperarse.')

    return {'ok': True, 'margen_unidad': margen_unidad, 'margen_pct': margen_pct,
            'punto_equilibrio_unidades': pe_unidades, 'punto_equilibrio_dinero': pe_dinero,
            'utilidad_mensual': utilidad_mensual, 'meses_recuperacion': meses_recuperacion,
            'alertas': alertas}

# ---------------------------------------------------------------------------
# 5. Semáforo, diagnóstico combinado y simulador
# ---------------------------------------------------------------------------
def semaforo_modelo(viabilidad, umbral_alta=UMBRAL_ALTA, umbral_media=UMBRAL_MEDIA):
    """Nivel según la viabilidad estimada por el modelo. Los umbrales se pueden ajustar."""
    if viabilidad >= umbral_alta:
        return 'Alta'
    if viabilidad >= umbral_media:
        return 'Media'
    return 'Baja'


def semaforo_financiero(fin):
    """Estado financiero según la utilidad, el margen y la recuperación de la inversión."""
    if fin['utilidad_mensual'] <= 0:
        return 'Pérdida'
    if fin['margen_pct'] < MARGEN_MINIMO or fin['meses_recuperacion'] > RECUPERACION_MAXIMA:
        return 'Ajustado'
    return 'Rentable'


def diagnostico(datos_idea, datos_fin, umbral_alta=UMBRAL_ALTA, umbral_media=UMBRAL_MEDIA):
    """Combina el resultado del modelo y el de la calculadora en un solo diagnóstico."""
    idea = evaluar_idea(datos_idea)
    fin = calcular_finanzas(datos_fin)
    errores = []
    if not idea['ok']:
        errores += idea['errores']
    if not fin['ok']:
        errores += fin['errores']
    if errores:
        return {'ok': False, 'errores': errores}

    nivel = semaforo_modelo(idea['viabilidad'], umbral_alta, umbral_media)
    estado = semaforo_financiero(fin)

    if estado == 'Pérdida':
        mensaje = 'Con el precio, los costos y las ventas ingresados, la idea pierde dinero cada mes. Ajusta esos datos antes de invertir.'
    elif nivel == 'Baja':
        mensaje = 'El modelo asocia estas características con un riesgo alto de incumplimiento. Revisa el monto, el sector y el plazo, y busca asesoría antes de invertir.'
    elif nivel == 'Alta' and estado == 'Rentable':
        mensaje = 'Buenas señales: riesgo bajo según el modelo y números rentables. Valida tus estimaciones con clientes reales antes de invertir.'
    else:
        mensaje = 'Resultado intermedio: revisa las alertas y usa el simulador para ver qué ajustes mejoran la idea.'

    return {'ok': True, 'idea': idea, 'finanzas': fin, 'nivel_modelo': nivel, 'estado_financiero': estado,
            'mensaje': mensaje + ' Es una estimación de apoyo a la decisión, no una garantía de éxito.'}


def simular(datos_idea, datos_fin):
    """Compara la situación actual con cuatro cambios que el emprendedor sí puede decidir."""
    base = diagnostico(datos_idea, datos_fin)
    if not base['ok']:
        return base

    escenarios = [
        ('Situación actual', {}, {}),
        ('Subir el precio 10 %', {}, {'precio_venta': datos_fin['precio_venta'] * 1.10}),
        ('Bajar el costo por unidad 10 %', {}, {'costo_unitario': datos_fin['costo_unitario'] * 0.90}),
        ('Vender 20 % más', {}, {'ventas_mensuales': datos_fin['ventas_mensuales'] * 1.20}),
        ('Pedir 30 % menos de financiamiento', {'monto': datos_idea['monto'] * 0.70}, {}),
    ]
    viab_base = base['idea']['viabilidad']
    util_base = base['finanzas']['utilidad_mensual']

    filas = []
    for nombre, cambios_idea, cambios_fin in escenarios:
        idea = evaluar_idea(dict(datos_idea, **cambios_idea))
        fin = calcular_finanzas(dict(datos_fin, **cambios_fin))
        if not (idea['ok'] and fin['ok']):
            continue
        meses = fin['meses_recuperacion']
        filas.append({
            'Escenario': nombre,
            'Viabilidad (%)': round(idea['viabilidad'] * 100, 1),
            'Cambio (pts)': round((idea['viabilidad'] - viab_base) * 100, 1),
            'Utilidad mensual (USD)': round(fin['utilidad_mensual'], 2),
            'Cambio utilidad (USD)': round(fin['utilidad_mensual'] - util_base, 2),
            'Recuperación (meses)': round(meses, 1) if meses is not None else '—',
        })
    return {'ok': True, 'tabla': pd.DataFrame(filas)}

# ---------------------------------------------------------------------------
# 6. Gráfico de factores
# ---------------------------------------------------------------------------
def etiqueta(col):
    fijas = {'Term': 'Plazo (meses)', 'GrAppv': 'Monto (USD)', 'NoEmp': 'Empleados actuales',
             'CreateJob': 'Empleos nuevos', 'RetainedJob': 'Empleos mantenidos',
             'NewBusiness': 'Negocio nuevo', 'IsFranchise': 'Franquicia',
             'UrbanRural_1': 'Zona urbana', 'UrbanRural_2': 'Zona rural'}
    if col in fijas:
        return fijas[col]
    if col.startswith('Industry_'):
        return 'Sector: ' + SECTORES_INV[col.replace('Industry_', '')]
    return col


def grafico_factores(n=10):
    """Gráfico de barras con las n variables más importantes del modelo."""
    estado = obtener_modelo()
    imp = pd.Series(estado['modelo'].feature_importances_, index=estado['columnas']
                    ).sort_values(ascending=False).head(n)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh([etiqueta(c) for c in imp.index][::-1], imp.values[::-1])
    ax.set_xlabel('Importancia en el modelo')
    ax.set_title('Factores que más pesan en la estimación')
    plt.tight_layout()
    plt.close(fig)
    return fig
