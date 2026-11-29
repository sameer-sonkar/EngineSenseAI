"""Optional full integer LiteRT export. Requires TensorFlow; not needed for C++ deployment."""
import argparse,pathlib,joblib,numpy as np
from engine import ROOT

def main():
    import tensorflow as tf
    p=argparse.ArgumentParser();p.add_argument('--models',type=pathlib.Path,default=ROOT/'models');a=p.parse_args();m=joblib.load(a.models/'tiny.joblib');sc,net=m.steps[0][1],m.steps[1][1];cal=np.load(a.models/'calibration.npy');w=list(net.coefs_);b=list(net.intercepts_)
    if len(net.classes_)==2:w[-1]=np.c_[np.zeros(w[-1].shape[0]),w[-1]];b[-1]=np.r_[0,b[-1]]
    # Fold StandardScaler into first dense weights/bias; input is raw 64-vector.
    w[0]=w[0]/sc.scale_[:,None];b[0]=b[0]-sc.mean_@w[0]
    model=tf.keras.Sequential([tf.keras.Input((64,)),tf.keras.layers.Dense(32,activation='relu'),tf.keras.layers.Dense(16,activation='relu'),tf.keras.layers.Dense(len(net.classes_),activation='softmax')]);
    for l,ww,bb in zip(model.layers,w,b):l.set_weights([ww.astype('float32'),bb.astype('float32')])
    c=tf.lite.TFLiteConverter.from_keras_model(model);c.optimizations=[tf.lite.Optimize.DEFAULT];c.representative_dataset=lambda:([x[None].astype('float32')] for x in cal);c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8];c.inference_input_type=tf.int8;c.inference_output_type=tf.int8;data=c.convert();(a.models/'tiny_int8.tflite').write_bytes(data);(a.models/'tiny_int8_model.h').write_text('#pragma once\nalignas(16) const unsigned char tiny_model[] = {'+','.join(str(v) for v in data)+'};\nconst unsigned int tiny_model_len = '+str(len(data))+';\n');print('INT8 export',len(data),'bytes; validate on held-out data before deploying')
if __name__=='__main__':main()
