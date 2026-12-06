// Detekcja uszkodzen wirnika (IMU) na ESP32 - jeden model naraz.
// Plytka: ESP32 Dev Module, Serial Monitor 115200.
//
// 1) Wybierz model: zostaw odkomentowany DOKLADNIE JEDEN z ponizszych include.
//#include "cnn_weights.h"
//#include "resnet_weights.h"
//#include "logreg_weights.h"
#include "forest_weights.h"

// 2) Reszta dziala sama - model_predict() to wybrany model.
#include <Arduino.h>
#include "esp32_models.h"
#include "test_data.h"   // okna testowe + wyniki z PC; do dzialania urzadzenia niepotrzebne

#define N_RUNS 50              // powtorzen inferencji na okno (do usrednienia czasu)
#define SAMPLE_RATE_HZ 500     // IMU w zbiorze: 500 Hz; okno 10 probek = 20 ms

static int argmax_cls(const float *v) {
  int b = 0;
  for (int k = 1; k < IMU_NCLS; k++) if (v[k] > v[b]) b = k;
  return b;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  const float budget_us = 1e6f * IMU_WIN / SAMPLE_RATE_HZ;
  Serial.printf("\nModel: %s | CPU %u MHz | wolny RAM %u B | okno %d x %d, klas %d\n",
                MODEL_NAME, getCpuFrequencyMhz(), ESP.getFreeHeap(), IMU_WIN, IMU_NF, IMU_NCLS);

  int agree = 0, correct = 0;
  float maxerr = 0.f;
  uint64_t tsum = 0;
  uint32_t tmin = 0xFFFFFFFF, tmax = 0, cnt = 0;
  for (int n = 0; n < NTEST; n++) {
    float lg[IMU_NCLS];
    int p = 0;
    for (int r = 0; r < N_RUNS; r++) {
      uint32_t t0 = micros();
      p = model_predict(TEST_X[n], lg);
      uint32_t dt = micros() - t0;
      if (dt < tmin) tmin = dt;
      if (dt > tmax) tmax = dt;
      tsum += dt;
      cnt++;
    }
    for (int k = 0; k < IMU_NCLS; k++) {
      float e = fabsf(lg[k] - MODEL_REF[n][k]);
      if (e > maxerr) maxerr = e;
    }
    agree += (p == argmax_cls(MODEL_REF[n]));
    correct += (p == TEST_Y[n]);
  }
  float tavg = (float)tsum / cnt;
  Serial.printf("zgodnosc z PC: %d/%d, poprawnych wzgl. etykiet: %d/%d, max blad: %g\n",
                agree, NTEST, correct, NTEST, maxerr);
  Serial.printf("czas inferencji: min %u us, srednio %.0f us, max %u us\n", tmin, tavg, tmax);
  Serial.printf("budzet okna %.0f us -> wykorzystanie %.1f %% (%s)\n", budget_us,
                100.f * tavg / budget_us, tavg < budget_us ? "nadaza w czasie rzeczywistym" : "ZA WOLNO");
}

void loop() {}
