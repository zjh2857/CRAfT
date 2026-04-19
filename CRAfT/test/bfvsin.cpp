#include "seal/seal.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <iomanip>
#include <algorithm>

using namespace std;
using namespace seal;

int main() {
    // --- 1. SEAL BFV      ---
    EncryptionParameters parms(scheme_type::bfv);
    size_t poly_modulus_degree = 8192;
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::BFVDefault(poly_modulus_degree));
    parms.set_plain_modulus(PlainModulus::Batching(poly_modulus_degree, 59));

    SEALContext context(parms);
    uint64_t M = parms.plain_modulus().value();
    size_t slot_count = poly_modulus_degree;

    double pi = 3.14159265358979323846;
    double delta_sq = static_cast<double>(M) / (1000000.0 * pi); //     
    double delta = sqrt(delta_sq);

    KeyGenerator keygen(context);
    SecretKey sk = keygen.secret_key();
    PublicKey pk; keygen.create_public_key(pk);
    Encryptor encryptor(context, pk);
    Evaluator evaluator(context);
    Decryptor decryptor(context, sk);
    BatchEncoder encoder(context);

    // --- 2.                  ---
    //     Python       params = [a0, a1, a2, ...]
    vector<double> params = {1.58335, 1.17478, 0.97644, 1.00022, 1.38000}; 
    double a0 = params[0];
    vector<double> As(params.begin() + 1, params.end());
    int num_layers = As.size();

    vector<double> x_orig(slot_count);      //    x
    vector<double> y_plain_tanh(slot_count); //    3:    Tanh
    vector<double> y_plain_nest(slot_count); //    2:      Sine
    vector<int64_t> x_int_he(slot_count);    //    1:     

    double range_start = -1.0, range_end = 1.0;
    for (size_t i = 0; i < slot_count; ++i) {
        x_orig[i] = range_start + i * (range_end - range_start) / (slot_count - 1);
        
        //       2:    Python   result = x / params[0]
        y_plain_nest[i] = x_orig[i] / a0;
        
        //       3:    Tanh   
        y_plain_tanh[i] = std::tanh(x_orig[i]);

        //       1 (HE):    x / a0    
        x_int_he[i] = static_cast<int64_t>(round((x_orig[i] / a0) * delta_sq));
    }

    Plaintext pt_x;
    encoder.encode(x_int_he, pt_x);
    Ciphertext ct_input;
    encryptor.encrypt(pt_x, ct_input);

    // --- 3.        (           ) ---
    random_device rd;
    mt19937_64 gen(rd());
    uniform_int_distribution<uint64_t> dist(0, M - 1);

    for (int l = 0; l < num_layers; ++l) {
        double A = As[l];

        // --- A.        ---
        vector<uint64_t> r_vec(slot_count);
        vector<int64_t> r_int_signed(slot_count);
        for (size_t i = 0; i < slot_count; ++i) {
            r_vec[i] = dist(gen);
            r_int_signed[i] = static_cast<int64_t>(r_vec[i]);
        }
        Plaintext pt_r;
        encoder.encode(r_int_signed, pt_r);
        Ciphertext ct_blinded;
        evaluator.add_plain(ct_input, pt_r, ct_blinded);

        Plaintext pt_v;
        decryptor.decrypt(ct_blinded, pt_v);
        vector<int64_t> v_int_vec;
        encoder.decode(pt_v, v_int_vec);

        vector<int64_t> sv_vec(slot_count), cv_vec(slot_count);
        vector<int64_t> p_cos_r_vec(slot_count), p_sin_r_vec(slot_count);
        for (size_t i = 0; i < slot_count; ++i) {
            double v_angle = static_cast<double>(v_int_vec[i]) / delta_sq;
            double r_angle = static_cast<double>(r_vec[i]) / delta_sq;
            
            sv_vec[i] = static_cast<int64_t>(round(sin(v_angle) * delta));
            cv_vec[i] = static_cast<int64_t>(round(cos(v_angle) * delta));
            p_cos_r_vec[i] = static_cast<int64_t>(round(A * cos(r_angle) * delta));
            p_sin_r_vec[i] = static_cast<int64_t>(round(A * sin(r_angle) * delta));
        }
        
        Plaintext psv, pcv, pt_A_cos_r, pt_A_sin_r;
        encoder.encode(sv_vec, psv); encoder.encode(cv_vec, pcv);
        encoder.encode(p_cos_r_vec, pt_A_cos_r); encoder.encode(p_sin_r_vec, pt_A_sin_r);
        
        Ciphertext ct_sv, ct_cv, t1, t2;
        encryptor.encrypt(psv, ct_sv); encryptor.encrypt(pcv, ct_cv);
        evaluator.multiply_plain(ct_sv, pt_A_cos_r, t1);
        evaluator.multiply_plain(ct_cv, pt_A_sin_r, t2);
        evaluator.sub(t1, t2, ct_input);

        // --- B.          (   Python result = a * sin(result)) ---
        for (size_t i = 0; i < slot_count; ++i) {
            y_plain_nest[i] = A * std::sin(y_plain_nest[i]);
        }
        cout << "Layer " << l + 1 << " Done." << endl;
    }

    // --- 4.             ---
    Plaintext pt_final;
    decryptor.decrypt(ct_input, pt_final);
    vector<int64_t> final_int_vec;
    encoder.decode(pt_final, final_int_vec);

    double max_err_he_vs_nest = 0.0;   //    vs      (    )
    double max_err_nest_vs_tanh = 0.0; //      vs Tanh (    )
    double max_err_he_vs_tanh = 0.0;   //    vs Tanh (     )

    for (size_t i = 0; i < slot_count; ++i) {
        int64_t val = final_int_vec[i];
        if (val > static_cast<int64_t>(M / 2)) val -= static_cast<int64_t>(M);
        double y_he = static_cast<double>(val) / delta_sq;

        max_err_he_vs_nest = max(max_err_he_vs_nest, abs(y_he - y_plain_nest[i]));
        max_err_nest_vs_tanh = max(max_err_nest_vs_tanh, abs(y_plain_nest[i] - y_plain_tanh[i]));
        max_err_he_vs_tanh = max(max_err_he_vs_tanh, abs(y_he - y_plain_tanh[i]));
    }

    // --- 5.      ---
    cout << "\n================          ================" << endl;
    cout << left << setw(35) << "1.      (Plain Nest vs Tanh):" << scientific << setprecision(10) << max_err_nest_vs_tanh << endl;
    cout << left << setw(35) << "2.      (HE vs Plain Nest):" << scientific << setprecision(10) << max_err_he_vs_nest << endl;
    cout << left << setw(35) << "3.       (HE vs Tanh):" << scientific << setprecision(10) << max_err_he_vs_tanh << endl;
    cout << "==================================================" << endl;

    return 0;
}