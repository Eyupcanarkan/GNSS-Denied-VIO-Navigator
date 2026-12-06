# GNSS-Denied VIO Navigator

*Developed by **Arkezit***

GNSS/GPS sinyalinin kesildigi veya karistirildigi (jamming/spoofing) ortamlarda otonom hava araclari (IHA) icin cok olcekli Lucas-Kanade Optik Akis, IMU acisal hiz telafisi ve 2B Kalman Filtresi (EKF) tabanli gorsel-ataletsel seyrusefer (VIO) cekirdegi.

![VIO + EKF Performans Raporu](evaluation/arkezit_vio_raporu.png)

## Mimari Bilesenler
- **arkezit_vo.py (v1.0):** Temel Lucas-Kanade optik akis prototipi
- **arkezit_vo_v2.py (v2.0):** Cok olcekli CLAHE kontrast esitleme ve otomatik raporlama
- **arkezit_vo_v3.py (v3.0):** IMU attitude de-rotation telafisi ve 2B Kalman Filtresi (EKF)
- **oto_demo.py:** Otonom kalkis, GPS jamming senaryosu ve telemetri kaydi
