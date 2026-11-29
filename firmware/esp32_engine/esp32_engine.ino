#include <ESP_I2S.h>
#include "engine_core.h"
// Example ESP32-S3 DevKit pins; verify your board pinout.
constexpr int BCLK=4, WS=5, DIN=6;
I2SClass mic;
static int32_t raw[engine::N];static float audio[engine::N], feat[64], p[CLASS_COUNT];
int last=-1, streak=0;
void setup(){Serial.begin(115200);engine::init();mic.setPins(BCLK,WS,-1,DIN);if(!mic.begin(I2S_MODE_STD,16000,I2S_DATA_BIT_WIDTH_32BIT,I2S_SLOT_MODE_MONO,I2S_STD_SLOT_LEFT)){Serial.println("I2S initialization failed");while(true)delay(1000);}Serial.println("EngineSense MCU online");}
void loop(){size_t n=mic.readBytes((char*)raw,sizeof(raw));if(n!=sizeof(raw)){Serial.println("Unknown: incomplete audio");last=-1;streak=0;return;}for(int i=0;i<engine::N;i++)audio[i]=raw[i]/2147483648.0f;unsigned long start=micros();if(!engine::features(audio,feat)){Serial.println("Unknown: quiet/clipped audio");last=-1;streak=0;return;}int k=engine::classify(feat,p);if(p[k]<.65f){last=-1;streak=0;}else if(k==last)streak++;else{last=k;streak=1;}Serial.print(streak>=3?LABELS[k]:"Unknown / collecting evidence");Serial.print(" score=");Serial.print(p[k],3);Serial.print(" DSP+ML ms=");Serial.println((micros()-start)/1000.0f);}
