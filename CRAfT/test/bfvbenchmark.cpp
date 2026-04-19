#include <seal/seal.h>
#include <iostream>
#include <chrono>
#include <vector>

using namespace std;
using namespace seal;

int main() {
    cout << "=== BFV        ===" << endl;

    // 1.     
    EncryptionParameters parms(scheme_type::bfv);
    
    //      : 8192
    size_t poly_modulus_degree = 8192;
    parms.set_poly_modulus_degree(poly_modulus_degree);

    //        (q):    N=8192 128                218  
    //       4 50       200              
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, { 50,50,50 }));

    //      (t): 59                (Batching) 59    
    parms.set_plain_modulus(PlainModulus::Batching(poly_modulus_degree, 59));

    SEALContext context(parms);

    //       
    cout << "-       (N): " << context.first_context_data()->parms().poly_modulus_degree() << endl;
    cout << "-      (t)   : " << context.first_context_data()->parms().plain_modulus().bit_count() << " bits" << endl;

    // 2.           
    KeyGenerator keygen(context);
    SecretKey secret_key = keygen.secret_key();
    PublicKey public_key;
    keygen.create_public_key(public_key);

    Encryptor encryptor(context, public_key);
    Evaluator evaluator(context);
    BatchEncoder batch_encoder(context);

    // 3.     :   8192 28      
    size_t slot_count = batch_encoder.slot_count();
    vector<uint64_t> pod_matrix(slot_count, 0ULL);
    uint64_t mask_28_bit = (1ULL << 28) - 1; // 28       (  2.68 )
    
    for (size_t i = 0; i < slot_count; i++) {
        //   28    (  /      )
        pod_matrix[i] = (static_cast<uint64_t>(rand()) * rand()) & mask_28_bit; 
    }

    Plaintext plain_data;
    Ciphertext encrypted_data;
    int iter = 1000; //        

    cout << "\n     (   " << iter << "  )...\n" << endl;

    // ==========================================
    //    1:    (Encode)   
    // ==========================================
    auto start = chrono::high_resolution_clock::now();
    for (int i = 0; i < iter; i++) {
        batch_encoder.encode(pod_matrix, plain_data);
    }
    auto end = chrono::high_resolution_clock::now();
    auto time_encode = chrono::duration_cast<chrono::microseconds>(end - start).count() / iter;
    cout << "[  ]        (Encoder): " << time_encode << "    (us)" << endl;

    //                 
    encryptor.encrypt(plain_data, encrypted_data);

    // ==========================================
    //    2:   -     (Ct-Pt Multiply)
    // ==========================================
    Plaintext plain_multiplier;
    batch_encoder.encode(pod_matrix, plain_multiplier); //         
    Ciphertext encrypted_result;

    start = chrono::high_resolution_clock::now();
    for (int i = 0; i < iter; i++) {
        //   :    *    (             budget     )
        evaluator.multiply_plain(encrypted_data, plain_multiplier, encrypted_result);
    }
    end = chrono::high_resolution_clock::now();
    auto time_mult = chrono::duration_cast<chrono::microseconds>(end - start).count() / iter;
    cout << "[  ]   -      : " << time_mult << "    (us)" << endl;

    // ==========================================
    //    3:     (Ciphertext Size)
    // ==========================================
    //                (        Zstandard     )
    auto raw_size = encrypted_result.save_size(compr_mode_type::none);
    auto zstd_size = encrypted_result.save_size(compr_mode_type::zstd);

    cout << "[  ]         (   ): " << raw_size / 1024.0 << " KB" << endl;
    cout << "[  ]         (Zstd  ): " << zstd_size / 1024.0 << " KB" << endl;

    return 0;
}