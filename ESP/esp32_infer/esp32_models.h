// esp32_models.h - inferencja modeli detekcji uszkodzen wirnika (IMU) na ESP32.
//
// Wejscie kazdej funkcji *_predict: jedno okno IMU, tablica int16_t [IMU_WIN * IMU_NF],
// uklad wierszowy: najpierw czas, potem kanaly (t0: A_ax..D_gz, t1: A_ax..D_gz, ...),
// w SUROWYCH jednostkach czujnika (tak jak w imu_windows.npz). Normalizacje robi ten plik.
//
// Wazne: PRZED tym plikiem dolacz DOKLADNIE JEDEN plik z wagami, np.
//     #include "cnn_weights.h"      (albo resnet_weights.h / logreg_weights.h / forest_weights.h)
// Plik wag sam definiuje HAVE_CNN / HAVE_RESNET / HAVE_LOGREG / HAVE_FOREST - na tej podstawie
// kompiluje sie tylko odpowiedni model. Skompilowanie bez wag lub z dwoma modelami = blad.
// Niezaleznie od modelu mozna wolac:  int klasa = model_predict(okno, logity);
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <math.h>

// Arduino kompiluje ESP32 z -Os; ten atrybut wymusza -O3 dla funkcji liczacych (nie usuwac).
#define IMU_FAST __attribute__((optimize("O3")))

#if !defined(HAVE_CNN) && !defined(HAVE_RESNET) && !defined(HAVE_LOGREG) && !defined(HAVE_FOREST)
#error "Dolacz plik z wagami (np. cnn_weights.h) PRZED esp32_models.h"
#endif
#if defined(HAVE_CNN) + defined(HAVE_RESNET) + defined(HAVE_LOGREG) + defined(HAVE_FOREST) > 1
#error "Dolacz tylko jeden plik *_weights.h naraz"
#endif

// ---------------------------------------------------------------------------
// Wspolne operacje: Conv1d (stride, zero-padding, opcjonalny ReLU) i MaxPool1d(2)
// Uklad tensora: [kanal][czas], czas ciagly w pamieci (jak w PyTorch: C x L).
// ---------------------------------------------------------------------------
#if defined(HAVE_CNN) || defined(HAVE_RESNET)
IMU_FAST static void imu_conv1d(const float *x, int Ci, int Li, const float *W, const float *B,
                       int Co, int K, int stride, int pad, int relu, float *y, int Lo) {
  for (int o = 0; o < Co; o++) {
    const float *Wo = W + o * Ci * K;
    float *yo = y + o * Lo;
    for (int t = 0; t < Lo; t++) {
      int t0 = t * stride - pad;
      int k0 = (t0 < 0) ? -t0 : 0;
      int k1 = (t0 + K > Li) ? (Li - t0) : K;
      int len = k1 - k0;
      float acc = B[o];
      for (int i = 0; i < Ci; i++) {
        const float *w = Wo + i * K + k0;
        const float *xi = x + i * Li + t0 + k0;
        for (int k = 0; k < len; k++) acc += w[k] * xi[k];
      }
      yo[t] = (relu && acc < 0.f) ? 0.f : acc;
    }
  }
}
#endif

#ifdef HAVE_CNN
IMU_FAST static void imu_maxpool2(const float *x, int C, int L, float *y) {
  int Lo = L / 2;
  for (int c = 0; c < C; c++)
    for (int t = 0; t < Lo; t++) {
      float a = x[c * L + 2 * t], b = x[c * L + 2 * t + 1];
      y[c * Lo + t] = a > b ? a : b;
    }
}

// ---------------------------------------------------------------------------
// 1D CNN (BatchNorm zlozony w Conv). Zwraca indeks klasy, logity opcjonalnie.
// ---------------------------------------------------------------------------
static float cnn_in[IMU_NF * IMU_WIN];
static float cnn_a1[CNN_C1 * CNN_L1], cnn_p1[CNN_C1 * CNN_L2];
static float cnn_a2[CNN_C2 * CNN_L2], cnn_p2[CNN_C2 * CNN_L3];
static float cnn_a3[CNN_C3 * CNN_L3];

IMU_FAST static int cnn_predict(const int16_t *win, float *logits) {
  for (int t = 0; t < IMU_WIN; t++)
    for (int f = 0; f < IMU_NF; f++)
      cnn_in[f * IMU_WIN + t] = ((float)win[t * IMU_NF + f] - CNN_MEAN[f]) / CNN_STD[f];
  imu_conv1d(cnn_in, IMU_NF, CNN_L1, CNN_W1, CNN_B1, CNN_C1, CNN_K1, 1, CNN_K1 / 2, 1, cnn_a1, CNN_L1);
  imu_maxpool2(cnn_a1, CNN_C1, CNN_L1, cnn_p1);
  imu_conv1d(cnn_p1, CNN_C1, CNN_L2, CNN_W2, CNN_B2, CNN_C2, CNN_K2, 1, CNN_K2 / 2, 1, cnn_a2, CNN_L2);
  imu_maxpool2(cnn_a2, CNN_C2, CNN_L2, cnn_p2);
  imu_conv1d(cnn_p2, CNN_C2, CNN_L3, CNN_W3, CNN_B3, CNN_C3, CNN_K3, 1, CNN_K3 / 2, 1, cnn_a3, CNN_L3);
  float gap[CNN_C3];
  for (int c = 0; c < CNN_C3; c++) {
    float s = 0.f;
    for (int t = 0; t < CNN_L3; t++) s += cnn_a3[c * CNN_L3 + t];
    gap[c] = s / CNN_L3;
  }
  int best = 0; float bv = -1e30f;
  for (int k = 0; k < IMU_NCLS; k++) {
    float s = CNN_BF[k];
    for (int c = 0; c < CNN_C3; c++) s += CNN_WF[k * CNN_C3 + c] * gap[c];
    if (logits) logits[k] = s;
    if (s > bv) { bv = s; best = k; }
  }
  return best;
}
#endif  // HAVE_CNN

#ifdef HAVE_RESNET
// ---------------------------------------------------------------------------
// ResNet1D (BatchNorm zlozony w Conv, 3 bloki rezydualne).
// ---------------------------------------------------------------------------
static float rn_buf[4][RN_MAXBUF];

IMU_FAST static void rn_block(const float *x, int Ci, int Li, int Co, int Lo, int stride,
                     const float *W1, const float *B1, const float *W2, const float *B2,
                     const float *WS, const float *BS, float *t1, float *sc, float *y) {
  imu_conv1d(x, Ci, Li, W1, B1, Co, 3, stride, 1, 1, t1, Lo);
  imu_conv1d(t1, Co, Lo, W2, B2, Co, 3, 1, 1, 0, y, Lo);
  const float *s = x;                       // skrot tozsamosciowy (Ci==Co, stride==1)
  if (WS) { imu_conv1d(x, Ci, Li, WS, BS, Co, 1, stride, 0, 0, sc, Lo); s = sc; }
  for (int i = 0; i < Co * Lo; i++) {
    float v = y[i] + s[i];
    y[i] = v > 0.f ? v : 0.f;
  }
}

IMU_FAST static int resnet_predict(const int16_t *win, float *logits) {
  float *in = rn_buf[3];                    // wejscie znormalizowane (NF x WIN) - bufor tymczasowy
  for (int t = 0; t < IMU_WIN; t++)
    for (int f = 0; f < IMU_NF; f++)
      in[f * IMU_WIN + t] = ((float)win[t * IMU_NF + f] - RN_MEAN[f]) / RN_STD[f];
  imu_conv1d(in, IMU_NF, IMU_WIN, RN_STEM_W, RN_STEM_B, RN_STEM_C, RN_STEM_K, 1, RN_STEM_K / 2, 1,
             rn_buf[0], IMU_WIN);
  rn_block(rn_buf[0], RN_B1_CI, RN_B1_LI, RN_B1_CO, RN_B1_LO, RN_B1_S,
           RN_B1_W1, RN_B1_B1, RN_B1_W2, RN_B1_B2, RN_B1_WS, RN_B1_BS, rn_buf[2], rn_buf[3], rn_buf[1]);
  rn_block(rn_buf[1], RN_B2_CI, RN_B2_LI, RN_B2_CO, RN_B2_LO, RN_B2_S,
           RN_B2_W1, RN_B2_B1, RN_B2_W2, RN_B2_B2, RN_B2_WS, RN_B2_BS, rn_buf[2], rn_buf[3], rn_buf[0]);
  rn_block(rn_buf[0], RN_B3_CI, RN_B3_LI, RN_B3_CO, RN_B3_LO, RN_B3_S,
           RN_B3_W1, RN_B3_B1, RN_B3_W2, RN_B3_B2, RN_B3_WS, RN_B3_BS, rn_buf[2], rn_buf[3], rn_buf[1]);
  float gap[RN_B3_CO];
  for (int c = 0; c < RN_B3_CO; c++) {
    float s = 0.f;
    for (int t = 0; t < RN_B3_LO; t++) s += rn_buf[1][c * RN_B3_LO + t];
    gap[c] = s / RN_B3_LO;
  }
  int best = 0; float bv = -1e30f;
  for (int k = 0; k < IMU_NCLS; k++) {
    float s = RN_FC_B[k];
    for (int c = 0; c < RN_B3_CO; c++) s += RN_FC_W[k * RN_B3_CO + c] * gap[c];
    if (logits) logits[k] = s;
    if (s > bv) { bv = s; best = k; }
  }
  return best;
}
#endif  // HAVE_RESNET

#if defined(HAVE_LOGREG) || defined(HAVE_FOREST)
// ---------------------------------------------------------------------------
// Cechy statystyczne okna - identyczne z imu_ml_features.extract_statistical_features:
// dla kazdego kanalu (A_ax, ..., D_gz): mean, std, min, max, rms, range, mean_abs_diff
// -> f[kanal * 7 + statystyka]. Sumy liczone na liczbach calkowitych (dokladnie).
// ---------------------------------------------------------------------------
#define IMU_NSTAT 7
#define IMU_NFEAT (IMU_NF * IMU_NSTAT)

IMU_FAST static void imu_features(const int16_t *w, float *f) {
  const float n = (float)IMU_WIN;
  for (int c = 0; c < IMU_NF; c++) {
    int32_t s = 0, sad = 0;
    int64_t ss = 0;
    int32_t mn = w[c], mx = w[c], prev = w[c];
    for (int t = 0; t < IMU_WIN; t++) {
      int32_t v = w[t * IMU_NF + c];
      s += v;
      ss += (int64_t)v * v;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      if (t > 0) { int32_t d = v - prev; sad += d < 0 ? -d : d; }
      prev = v;
    }
    int64_t var_num = (int64_t)IMU_WIN * ss - (int64_t)s * s;   // n^2 * wariancja (dokladnie)
    if (var_num < 0) var_num = 0;
    float *o = f + c * IMU_NSTAT;
    o[0] = (float)s / n;                          // mean
    o[1] = sqrtf((float)var_num) / n;             // std (ddof=0, jak numpy)
    o[2] = (float)mn;                             // min
    o[3] = (float)mx;                             // max
    o[4] = sqrtf((float)ss / n);                  // rms
    o[5] = (float)(mx - mn);                      // range (ptp)
    o[6] = (IMU_WIN > 1) ? (float)sad / (float)(IMU_WIN - 1) : 0.f;   // mean_abs_diff
  }
}
#endif

#ifdef HAVE_LOGREG
// ---------------------------------------------------------------------------
// Regresja logistyczna (StandardScaler + LogisticRegression): logit = W * z + b
// ---------------------------------------------------------------------------
IMU_FAST static int logreg_predict(const int16_t *win, float *logits) {
  float f[IMU_NFEAT];
  imu_features(win, f);
  for (int j = 0; j < IMU_NFEAT; j++) f[j] = (f[j] - LR_MEAN[j]) / LR_SCALE[j];
  int best = 0; float bv = -1e30f;
  for (int k = 0; k < IMU_NCLS; k++) {
    float s = LR_B[k];
    const float *w = LR_W + (size_t)k * IMU_NFEAT;
    for (int j = 0; j < IMU_NFEAT; j++) s += w[j] * f[j];
    if (logits) logits[k] = s;
    if (s > bv) { bv = s; best = k; }
  }
  return best;
}
#endif

#ifdef HAVE_FOREST
// ---------------------------------------------------------------------------
// Random Forest: drzewa w ukladzie DFS (lewe dziecko = nastepny wezel).
//   wezel wewnetrzny: RF_FEAT = indeks cechy, RF_THR = prog, RF_RIGHT = przesuniecie do prawego dziecka
//   lisc:             RF_FEAT = 255, RF_RIGHT = klasa
// Glosowanie wiekszosciowe; "logits" = liczba glosow na klase (opcjonalnie).
// ---------------------------------------------------------------------------
IMU_FAST static int forest_predict(const int16_t *win, float *logits) {
  float f[IMU_NFEAT];
  imu_features(win, f);
  uint16_t votes[IMU_NCLS] = {0};
  for (int tr = 0; tr < RF_NTREES; tr++) {
    uint32_t n = RF_ROOT[tr];
    while (RF_FEAT[n] != 255) n = (f[RF_FEAT[n]] <= RF_THR[n]) ? n + 1 : n + RF_RIGHT[n];
    votes[RF_RIGHT[n]]++;
  }
  int best = 0;
  for (int k = 0; k < IMU_NCLS; k++) {
    if (logits) logits[k] = (float)votes[k];
    if (votes[k] > votes[best]) best = k;
  }
  return best;
}
#endif

// ---------------------------------------------------------------------------
// Wspolny interfejs: model_predict(), MODEL_NAME, MODEL_REF (wyniki PC w test_data.h)
// ---------------------------------------------------------------------------
#if defined(HAVE_CNN)
#define model_predict cnn_predict
#define MODEL_NAME "1D CNN"
#define MODEL_REF REF_CNN
#elif defined(HAVE_RESNET)
#define model_predict resnet_predict
#define MODEL_NAME "ResNet1D"
#define MODEL_REF REF_RESNET
#elif defined(HAVE_LOGREG)
#define model_predict logreg_predict
#define MODEL_NAME "Regresja logistyczna"
#define MODEL_REF REF_LOGREG
#elif defined(HAVE_FOREST)
#define model_predict forest_predict
#define MODEL_NAME "Random Forest"
#define MODEL_REF REF_FOREST
#endif
