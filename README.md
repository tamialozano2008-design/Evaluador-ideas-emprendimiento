# Evaluador de ideas de emprendimiento

Prototipo de inteligencia artificial que estima la **viabilidad de una idea de emprendimiento** y revisa si sus
números **ganan dinero**. Proyecto integrador de *Introducción a la Ingeniería en Inteligencia Artificial*
(Fase II), **Equipo 12**: Tamia Lozano, Ainhoa Fogacho y Bryana Coronel.

> Es una herramienta de **apoyo a la decisión**. No garantiza el éxito de un negocio, ni reemplaza el criterio
> humano ni la asesoría profesional.

## Qué hace

La persona escribe los datos de su idea (sector, tipo de negocio, zona, empleados, monto, plazo) y sus datos
financieros mensuales (precio, costo, ventas, gastos fijos e inversión inicial). La página muestra:

- **Viabilidad** estimada por un modelo XGBoost, con un **semáforo** (Alta, Media o Baja) de umbrales ajustables.
  La viabilidad se calcula como 100 % menos la probabilidad de incumplimiento de un préstamo.
- **Estado financiero** (Rentable, Ajustado o Pérdida), punto de equilibrio, utilidad mensual y meses para
  recuperar la inversión.
- Un **simulador «¿qué pasaría si…?»** con cuatro cambios (precio, costo, ventas y financiamiento).
- El **gráfico de los factores** que más pesan en el modelo.
- **Validación** de los datos, con avisos cuando están fuera del rango con el que se entrenó el modelo.

## Código base, datos y licencias

| Recurso | Fuente | Licencia |
|---|---|---|
| Código base | *SBA Loan Approval Analysis*, de Kevin Miller (Kaggle): https://www.kaggle.com/code/kevinm6720/sba-loan-approval-analysis | Apache 2.0 |
| Datos | *Should This Loan be Approved or Denied?* (`SBAnational.csv`), de la U.S. Small Business Administration, publicado por Li, Mickel y Taylor (2018): https://doi.org/10.1080/10691898.2018.1434342 | CC BY-SA 4.0  |

Este proyecto es una **versión derivada y modificada** del notebook de Kevin Miller; conserva la licencia
Apache 2.0 y la atribución al autor original. Los cambios del equipo están descritos en el informe técnico
(sección 4). **El conjunto de datos no se incluye en este repositorio**: hay que descargarlo (ver más abajo).

## Contenido del repositorio

```
├── app.py                    Interfaz web (Gradio)
├── evaluador.py              Datos, modelo, validación, calculadora, semáforo y simulador
├── prueba_reproducible.py    Caso de prueba reproducible
├── requirements.txt          Versiones exactas de las librerías
├── notebooks/                Notebook de Google Colab con el desarrollo y las pruebas
├── data/                     Aquí se coloca el archivo de datos descargado
└── README.md
```

## Requisitos

- **Python 3.11 o superior.**
- Conexión a internet para instalar las librerías y descargar los datos.
- Unos 2 GB de memoria libre (el archivo de datos tiene unas 900.000 filas).

## Instalación

```bash
# 1) Clonar el repositorio
git clone https://github.com/tamialozano2008-design/Evaluador-ideas-emprendimiento.git
cd Evaluador-ideas-emprendimiento

# 2) Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate

# 3) Instalar las librerías con las versiones del proyecto
pip install -r requirements.txt
```

## Datos

1. Entra a https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied
   (se necesita una cuenta gratuita de Kaggle).
2. Pulsa **Download** y guarda el archivo.
3. Coloca `SBAnational.csv.zip` (o `SBAnational.csv`) dentro de la carpeta `data/`. **No hace falta descomprimirlo.**

## Ejecución

```bash
python app.py
```

- La **primera vez** el programa limpia los datos y entrena el modelo, y lo guarda en `modelo/modelo.joblib`.
  Tarda entre uno y varios minutos y muestra el reporte de validación. Las siguientes veces carga el modelo
  guardado y abre en segundos.
- Abre en el navegador la dirección que aparece en la consola: **http://127.0.0.1:7860**
- Para generar además un enlace público temporal: `python app.py --share`

La página trae cargada una idea de ejemplo (venta de galletas): pulsa **Evaluar**.

## Caso de prueba reproducible

```bash
python prueba_reproducible.py
```

Ejecuta el caso 1 del informe (venta de galletas) y el caso de datos inválidos, y comprueba:

| Dato | Resultado esperado |
|---|---|
| Margen por unidad | 0,60 USD (60 %) |
| Punto de equilibrio | 500 unidades al mes |
| Utilidad mensual | 600 USD |
| Recuperación de la inversión | 3,3 meses |
| Estado financiero | Rentable |
| Viabilidad del modelo | cercana a 95,7 % (nivel Alta) |
| Datos inválidos (monto vacío y plazo 0) | se rechazan con 2 errores |

Al final imprime `TODAS LAS COMPROBACIONES PASARON`. Los resultados financieros son exactos; la viabilidad puede
variar muy poco si cambian las versiones de las librerías.

## Resultados del modelo

Con 82.453 préstamos de validación, el XGBoost con variables que conoce el emprendedor obtuvo una exactitud de
0,928, un recall de 0,870 y un F1 de 0,871 para los préstamos incumplidos (ver sección 6 del informe).

## Limitaciones

- El modelo se entrenó con préstamos a pequeñas empresas de EE. UU. hasta 2010; puede no representar otros
  países ni microemprendimientos con muy poco capital.
- Estima el riesgo de incumplimiento de un préstamo, no la rentabilidad directa de un negocio.
- El resultado depende mucho del **plazo** ingresado.
- La calculadora financiera solo es tan realista como los datos que ingrese la persona usuaria.

## Notebook de Google Colab

La carpeta `notebooks/` contiene el notebook con todo el desarrollo, las evidencias y las pruebas del informe.
Para usarlo en Colab: sube el notebook, sube `SBAnational.csv.zip` a `/content/dataset/` y ejecuta
**Entorno de ejecución → Ejecutar todas**.

## Licencia

Código derivado de un notebook con licencia Apache 2.0 (ver el archivo `LICENSE`). Los datos pertenecen a sus
autores y se rigen por la licencia indicada en Kaggle.
