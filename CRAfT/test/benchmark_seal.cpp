#include <seal/seal.h>
#include <iostream>
#include <chrono>
#include <vector>
#include <random>
#include <iomanip>

using namespace std;
using namespace seal;

int main()
{
    cout << "==========================================================" << endl;
    cout << "  SEAL Benchmark: Encode vs Multiply-Plain vs Multiply-Cipher" << endl;
    cout << "==========================================================" << endl;

    size_t poly_modulus_degree = 8192;
    //             60, 40, 40, 60 bit
    auto coeff_modulus = CoeffModulus::Create(poly_modulus_degree, { 60, 40, 40, 60 });
    double scale = pow(2.0, 40);

    // ==========================================
    // BFV      
    // ==========================================
    EncryptionParameters parms_bfv(scheme_type::bfv);
    parms_bfv.set_poly_modulus_degree(poly_modulus_degree);
    parms_bfv.set_coeff_modulus(coeff_modulus);
    parms_bfv.set_plain_modulus(PlainModulus::Batching(poly_modulus_degree, 20));
    SEALContext context_bfv(parms_bfv);

    KeyGenerator keygen_bfv(context_bfv);
    PublicKey public_key_bfv;
    keygen_bfv.create_public_key(public_key_bfv);
    Encryptor encryptor_bfv(context_bfv, public_key_bfv);
    Evaluator evaluator_bfv(context_bfv);
    BatchEncoder encoder_bfv(context_bfv);

    // ==========================================
    // CKKS      
    // ==========================================
    EncryptionParameters parms_ckks(scheme_type::ckks);
    parms_ckks.set_poly_modulus_degree(poly_modulus_degree);
    parms_ckks.set_coeff_modulus(coeff_modulus);
    SEALContext context_ckks(parms_ckks);

    KeyGenerator keygen_ckks(context_ckks);
    PublicKey public_key_ckks;
    keygen_ckks.create_public_key(public_key_ckks);
    Encryptor encryptor_ckks(context_ckks, public_key_ckks);
    Evaluator evaluator_ckks(context_ckks);
    CKKSEncoder encoder_ckks(context_ckks);

    // ==========================================
    //     
    // ==========================================
    size_t slot_count = poly_modulus_degree / 2;
    vector<uint64_t> bfv_input(slot_count);
    vector<double> ckks_input(slot_count);

    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<uint64_t> dist_int(1, 100);
    uniform_real_distribution<double> dist_real(1.0, 100.0);

    for (size_t i = 0; i < slot_count; i++) {
        bfv_input[i] = dist_int(gen);
        ckks_input[i] = dist_real(gen);
    }

    Plaintext plain_bfv, plain_ckks;
    
    //          “     ”  
    Ciphertext encrypted_bfv_1, encrypted_bfv_2;
    Ciphertext encrypted_ckks_1, encrypted_ckks_2;
    Ciphertext dest_cipher;

    //         
    encoder_bfv.encode(bfv_input, plain_bfv);
    encryptor_bfv.encrypt(plain_bfv, encrypted_bfv_1);
    encryptor_bfv.encrypt(plain_bfv, encrypted_bfv_2);

    encoder_ckks.encode(ckks_input, scale, plain_ckks);
    encryptor_ckks.encrypt(plain_ckks, encrypted_ckks_1);
    encryptor_ckks.encrypt(plain_ckks, encrypted_ckks_2);

    // ------------------------------------------------------------------
    //       CKKS (      )
    // ------------------------------------------------------------------
    size_t MATIRXSLOT = slot_count; 
    vector<double> dummy_ws(MATIRXSLOT, 0.0); 
    dummy_ws[0] = 1.0;
    Plaintext w_plain_dummy;
    encoder_ckks.encode_coff(dummy_ws, scale, w_plain_dummy);

    int iterations = 1000;

    cout << "Polynomial Degree: " << poly_modulus_degree << endl;
    cout << "Slots processed  : " << slot_count << " elements" << endl;
    cout << "Iterations       : " << iterations << endl;
    cout << "----------------------------------------------------------" << endl;

    auto measure_time = [&](const string& name, auto func) {
        auto start = chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; i++) {
            func();
        }
        auto end = chrono::high_resolution_clock::now();
        auto duration = chrono::duration_cast<chrono::microseconds>(end - start).count();
        cout << left << setw(30) << name << ": " 
             << duration / (double)iterations << " us / op" << endl;
    };

    // ==========================================
    //    1:      (Encode)
    // ==========================================
    measure_time("BFV Encode", [&]() {
        encoder_bfv.encode(bfv_input, plain_bfv);
    });

    measure_time("CKKS Encode (Standard)", [&]() {
        encoder_ckks.encode(ckks_input, scale, plain_ckks);
    });

    measure_time("Mod-CKKS Encode (coff)", [&]() {
        encoder_ckks.encode_coff(dummy_ws, scale, w_plain_dummy);
    });

    cout << "----------------------------------------------------------" << endl;

    // ==========================================
    //    2:         (Multiply Plain)
    // ==========================================
    measure_time("BFV Multiply Plain", [&]() {
        evaluator_bfv.multiply_plain(encrypted_bfv_1, plain_bfv, dest_cipher);
    });

    measure_time("CKKS Multiply Plain (Std)", [&]() {
        evaluator_ckks.multiply_plain(encrypted_ckks_1, plain_ckks, dest_cipher);
    });

    measure_time("Mod-CKKS Multiply Plain", [&]() {
        evaluator_ckks.multiply_plain(encrypted_ckks_1, w_plain_dummy, dest_cipher);
    });

    cout << "----------------------------------------------------------" << endl;

    // ==========================================
    //    3:        (Multiply Cipher)
    // ==========================================
    measure_time("BFV Multiply Cipher", [&]() {
        evaluator_bfv.multiply(encrypted_bfv_1, encrypted_bfv_2, dest_cipher);
    });

    measure_time("CKKS Multiply Cipher", [&]() {
        evaluator_ckks.multiply(encrypted_ckks_1, encrypted_ckks_2, dest_cipher);
    });

    cout << "==========================================================" << endl;

    return 0;
}