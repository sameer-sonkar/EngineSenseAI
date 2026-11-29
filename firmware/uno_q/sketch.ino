#include <Arduino_RouterBridge.h>
#include "engine_core.h"
#include <string>
static float f[64]; static int filled=0;
int acoustic_status(){return 1;}
int acoustic_reset(){filled=0;return 0;}
int acoustic_feature(float x){if(filled>=64)return -1;f[filled++]=x;return filled;}
std::string acoustic_predict(){if(filled!=64)return "INCOMPLETE";float p[CLASS_COUNT];int k=engine::classify(f,p);filled=0;return std::to_string(k)+","+std::to_string(p[k]);}
void setup(){Bridge.begin();Bridge.provide("acoustic_status",acoustic_status);Bridge.provide("acoustic_reset",acoustic_reset);Bridge.provide("acoustic_feature",acoustic_feature);Bridge.provide("acoustic_predict",acoustic_predict);}
void loop(){delay(10);}
