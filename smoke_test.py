from data_ingest import generate_synthetic_air_quality
from forecasting import forecast_pollutant
from anomaly import detect_anomalies
from index import add_psi_column
from explain import explain_anomaly


df = generate_synthetic_air_quality(days=2)
print('rows', len(df), 'cities', df['city'].nunique())
forecast = forecast_pollutant(df[df['city'] == 'Chennai'].copy(), pollutant='pm2_5', periods=6)
print('forecast_rows', len(forecast))
ans = detect_anomalies(df)
print('anomalies', int(ans['is_anomaly'].sum()))
psi_df = add_psi_column(ans)
print('psi_minmax', round(float(psi_df['psi'].min()), 3), round(float(psi_df['psi'].max()), 3))
fig1, fig2, msg = explain_anomaly(psi_df, pollutant_cols=['pm2_5', 'pm10', 'no2', 'so2', 'co', 'o3'], anomaly_index=max(0, len(psi_df) - 1))
print('msg_prefix', msg[:90])
