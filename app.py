import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

st.set_page_config(page_title='Riesgo crediticio | Grupo 16', page_icon='📊', layout='wide')
BASE = Path(__file__).resolve().parent
@st.cache_resource
def cargar_modelo():
    return joblib.load(BASE/'modelo_credito.pkl'), joblib.load(BASE/'configuracion.pkl')
@st.cache_data
def cargar_datos():
    return pd.read_csv(BASE/'datos_dashboard.csv')
try:
    modelo, config = cargar_modelo()
    df = cargar_datos()
except Exception as e:
    st.error(f'No se pudieron cargar los archivos del proyecto: {e}')
    st.stop()
objetivo = 'default_next_month'
if objetivo not in df.columns or not set(config['variables_originales']).issubset(df.columns):
    st.error('Las columnas del CSV no coinciden con la configuración.'); st.stop()
st.title('Análisis de riesgo crediticio')
st.caption('Solemne III · Introducción a la Ciencia de Datos · Grupo 16 · UCI Default of Credit Card Clients')
pagina = st.sidebar.radio('Sección', ['Resumen general','Análisis exploratorio','Evaluación del modelo','Predicción de un cliente'])
st.sidebar.caption('Proyecto académico · Semilla 16')
if pagina == 'Resumen general':
    a,b,c,d = st.columns(4)
    a.metric('Clientes',f'{len(df):,}'); b.metric('Incumplimiento observado',f'{df[objetivo].mean():.2%}'); c.metric('Edad promedio',f'{df.X5.mean():.1f} años'); d.metric('Crédito promedio',f'{df.X1.mean():,.0f} TWD')
    conteo=df[objetivo].map({0:'No incumplió',1:'Incumplió'}).value_counts().rename_axis('Resultado').reset_index(name='Clientes')
    st.plotly_chart(px.pie(conteo,names='Resultado',values='Clientes',hole=.45,title='Distribución de incumplimiento'),use_container_width=True)
    st.write('Objetivo: identificar clientes que podrían requerir revisión preventiva. Criterio de éxito: Recall de clase positiva ≥ 70 %.')
    st.info('Datos históricos de Taiwán (2005). No representan necesariamente a clientes actuales de Chile.')
elif pagina == 'Análisis exploratorio':
    edad=st.slider('Rango de edad',int(df.X5.min()),int(df.X5.max()),(int(df.X5.min()),int(df.X5.max())))
    credito=st.slider('Límite de crédito (TWD)',int(df.X1.min()),int(df.X1.max()),(int(df.X1.min()),int(df.X1.max())))
    f=df[df.X5.between(*edad)&df.X1.between(*credito)].copy()
    if f.empty: st.warning('No hay registros para estos filtros.'); st.stop()
    a,b=st.columns(2); a.metric('Clientes seleccionados',len(f)); b.metric('Tasa observada',f'{f[objetivo].mean():.2%}')
    f['Resultado']=f[objetivo].map({0:'No incumplió',1:'Incumplió'})
    st.plotly_chart(px.histogram(f,x='X1',color='Resultado',barmode='overlay',opacity=.65,labels={'X1':'Límite de crédito (TWD)'},title='Distribución del límite de crédito'),use_container_width=True)
    g=f.groupby('X6')[objetivo].agg(['mean','size']).reset_index(); g['Tasa (%)']=g['mean']*100
    st.plotly_chart(px.bar(g,x='X6',y='Tasa (%)',hover_data=['size'],labels={'X6':'Estado de pago reciente','size':'Clientes'},title='Tasa de incumplimiento por estado de pago'),use_container_width=True)
    st.caption('Las categorías con pocos registros pueden presentar tasas inestables. Las asociaciones no implican causalidad.')
elif pagina == 'Evaluación del modelo':
    st.subheader('Resultados observados en el cuaderno')
    tabla=pd.DataFrame({'Modelo':['Dummy mayoritario','Regresión logística','Random Forest','Regresión logística mejorada'],'Accuracy':[.778750,.687778,.794861,.6803],'Precision':[0,.379993,.536990,.38],'Recall':[0,.650973,.528562,.705],'F1':[0,.479870,.532743,.4938],'ROC-AUC':[.5,.727448,.777487,.7513]})
    st.dataframe(tabla,hide_index=True,use_container_width=True)
    fig=px.bar(tabla,x='Modelo',y='Recall',title='Recall en prueba'); fig.add_hline(y=.7,line_dash='dash',annotation_text='Meta 70 %'); st.plotly_chart(fig,use_container_width=True)
    st.plotly_chart(go.Figure(go.Heatmap(z=[[3775,1832],[470,1123]],x=['Predicción 0','Predicción 1'],y=['Real 0','Real 1'],text=[[3775,1832],[470,1123]],texttemplate='%{text}',colorscale='Blues')).update_layout(title='Matriz de confusión · 7.200 registros'),use_container_width=True)
    st.write('Tras excluir 16 coincidencias entre entrenamiento y prueba: Recall 70,46 %, ROC-AUC 75,15 % (7.184 registros).')
    st.caption('Resultados fijos del cuaderno, no recalculados con los filtros. El conjunto de prueba fue consultado previamente; la evaluación no es completamente independiente.')
else:
    st.subheader('Simulación de un registro nuevo')
    st.caption('Completa los 23 campos. Los montos están expresados en TWD. No ingreses nombres ni datos identificatorios.')
    nombres=['Límite de crédito','Sexo (código)','Educación (código)','Estado civil (código)','Edad']+[f'Estado de pago — mes {m}' for m in ['septiembre','agosto','julio','junio','mayo','abril']]+[f'Facturación — {m}' for m in ['septiembre','agosto','julio','junio','mayo','abril']]+[f'Pago — {m}' for m in ['septiembre','agosto','julio','junio','mayo','abril']]
    valores={}
    with st.form('registro'):
        cols=st.columns(3)
        for i,nombre in enumerate(nombres,1):
            c=f'X{i}'
            with cols[(i-1)%3]:
                if i in [2,3,4,6,7,8,9,10,11]:
                    valores[c]=st.selectbox(nombre,sorted(df[c].unique().tolist()),index=None,placeholder='Seleccionar',key=c)
                else:
                    valores[c]=st.number_input(nombre,min_value=int(df[c].min()),max_value=int(df[c].max()),value=None,step=1,key=c)
        enviar=st.form_submit_button('Calcular alerta')
    st.caption('Códigos históricos: sexo 1/2; educación 1 posgrado, 2 universidad, 3 secundaria, 4 otros; estado civil 1 casado, 2 soltero, 3 otros. Otros códigos observados requieren cautela. En historial de pagos, valores positivos representan meses de atraso.')
    if enviar:
        if any(v is None for v in valores.values()): st.error('Completa todos los campos antes de calcular.'); st.stop()
        x=pd.DataFrame([valores])[config['variables_originales']]
        x['max_delay']=x[[f'X{i}' for i in range(6,12)]].max(axis=1).clip(lower=0)
        x['avg_bill_amount']=x[[f'X{i}' for i in range(12,18)]].mean(axis=1)
        x['payment_to_bill_ratio']=x[[f'X{i}' for i in range(18,24)]].sum(axis=1)/x[[f'X{i}' for i in range(12,18)]].abs().sum(axis=1).replace(0,np.nan)
        p=float(modelo.predict_proba(x[config['variables_modelo']])[0,1]); u=config['umbral']
        st.metric('Puntaje estimado de incumplimiento',f'{p:.2%}')
        if p>=u: st.warning('Alerta: priorizar revisión preventiva humana.')
        else: st.info('Sin alerta según el umbral actual. No garantiza cumplimiento.')
        st.caption(f'Umbral: {u:.2f}. El puntaje no está calibrado como probabilidad real. No usar para aprobar o rechazar créditos.')
