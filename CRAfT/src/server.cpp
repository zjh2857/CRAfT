#include "../include/p2p.h"
#include <unistd.h>
#include <sstream>
#include <sys/socket.h>
#include <chrono>
#include <thread>

Server::Server(int id, int p) : my_id(id), port(p), context(get_context()), evaluator(context), keygen(context),
                                context_alt(get_context_alt()), evaluator_alt(context_alt),
                                context_sin(get_context_sin()), evaluator_sin(context_sin)  {}

void Server::start() {
    int server_fd = setup_server_socket(port);
    if (server_fd < 0) {
        cerr << "Server failed to start on port " << port << endl;
        return;
    }
    
    cout << "Server " << my_id << " started on port " << port << endl;
    
    sk = keygen.secret_key();
    encryptor = make_shared<Encryptor>(context, sk);
    decryptor = make_shared<Decryptor>(context, sk);

    encoder = make_shared<CKKSEncoder>(context);

    encoder_alt = make_shared<BatchEncoder>(context_alt);

    keygen_alt = make_shared<KeyGenerator>(context_alt);
    sk_alt = keygen_alt->secret_key();
    // keygen_alt->create_public_key(pk_alt);
    keygen_alt->create_relin_keys(rlk_alt);
    keygen_alt->create_galois_keys(glk_alt); // <-- [  ]           

    encryptor_alt = make_shared<Encryptor>(context_alt, sk_alt);
    decryptor_alt = make_shared<Decryptor>(context_alt, sk_alt);

    encoder_sin = make_shared<BatchEncoder>(context_sin);



    keygen_sin = make_shared<KeyGenerator>(context_sin);
    sk_sin = keygen_sin->secret_key();
    keygen_sin->create_relin_keys(rlk_sin);
    encryptor_sin = make_shared<Encryptor>(context_sin, sk_sin);
    decryptor_sin = make_shared<Decryptor>(context_sin, sk_sin);
    
    while (true) {
        int client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd >= 0) {
            thread(&Server::handle_client, this, client_fd).detach();
        }
    }
    close(server_fd);
}

void Server::handle_client(int fd) {
    while (true) {
        PacketHeader h = recv_header(fd);
        if (h.type == -1) break;
        




        long long st = get_absolute_microseconds();
        std::cout << __FILE__ << ":" << __LINE__ << std::endl;
        
        string body = recv_body(fd, h.size);
        if (body.empty() && h.size > 0) break;

        long long ed = get_absolute_microseconds();
        std::cout << __FILE__ << ":" << __LINE__ << std::endl;
        
        lanData += h.size;
        cout <<"[MSG] " << get_msg_name(h.type) << "[WAN] " << h.size << " speed" << 1.0 * h.size / (ed-st)<< endl;

        switch(h.type) {
            case MSG_HELLO: handle_hello(h, fd); break;
            case MSG_KEYS: handle_keys(h, body, fd); break;
            // case MSG_BATCH_CALC_REQ: handle_batch_calc(h, body, fd); break;
            case MSG_Q_MUL_K_DIRECT_LEECHER_FINAL_REQ: handle_qk_calc(h, body, fd); break;
            // case MSG_QK_BATCH_CALC_REQ: handle_qk_batch_calc(h, body, fd); break;

            case MSG_MLP_SEEDER_REQ: handle_matrix_batch(h, body, fd); break;
            // case MSG_EXP_DIRECT_LEECHER_REQ: handle_exp_direct(h, body, fd); break;
            case MSG_QK_MUL_V_DIRECT_LEECHER_REQ: handle_qk_mul_v_direct(h, body, fd); break;
            case MSG_QKV_DIRECT_LEECHER_FINAL_REQ: handle_qkv_direct(h, body, fd); break;
            case MSG_ERF_DIRECT_LEECHER_REQ: handle_erf_direct(h, body, fd); break;
            case MSG_GELU_DIRECT_LEECHER_REQ: handle_gelu_direct(h, body, fd); break;

            case MSG_SOFTMAX_DIRECT_LEECHER_REQ: handle_softmax_direct(h, body, fd); break;

        }
    }
    
    close(fd);
    cleanup_client(fd);
}



void Server::handle_hello(const PacketHeader& h, int fd) {
    lock_guard<mutex> lock(map_mutex);
    node_sockets[h.sender_id] = fd;
    user_shares[h.sender_id];
    rounds[h.sender_id] = 0;
    mlp_stage[h.sender_id] = 0;
    cout << "Server: Node " << h.sender_id << " connected" << endl;
}

void Server::handle_keys(const PacketHeader& h, const string& body, int fd) {
    stringstream ss(body);
    RelinKeys client_rlk;
    GaloisKeys client_glk; // <-- [  ]
    try {
        client_rlk.load(context_alt, ss);
        client_glk.load(context_alt, ss); // <-- [  ]      

        lock_guard<mutex> lock(map_mutex);
        user_keys[h.sender_id] = client_rlk;
        user_glk_keys[h.sender_id] = client_glk; // <-- [  ]    Server   map  
        cout << "Server: Received keys from " << h.sender_id << endl;
        stringstream reply_ss;
        rlk_alt.save(reply_ss);
        glk_alt.save(reply_ss);
        std::cout << __FILE__ << ":" << __LINE__ << std::endl;
        
        //       MSG_SERVER_KEYS_RESP             enum     
        send_packet(fd, MSG_SERVER_KEYS_RESP, my_id, reply_ss.str()); 
        std::cout << __FILE__ << ":" << __LINE__ << std::endl;
        
    } catch (...) {
        cerr << "Server: Failed to load keys from " << h.sender_id << endl;
    }
}

// void Server::handle_batch_calc(const PacketHeader& h, const string& body, int fd) {
//     stringstream ss(body);
//     int count;
//     ss.read((char*)&count, sizeof(int));

//     stringstream resp_ss;
//     resp_ss.write((char*)&count, sizeof(int));

//     Plaintext plain;
//     encoder->encode(0, get_scale(), plain);
    
//     Ciphertext dummy;
//     encryptor->encrypt_symmetric(plain,dummy);
//     int degree = dummy.poly_modulus_degree();
//     int size = dummy.coeff_modulus_size();
    
//     for (int i = 0; i < count; ++i) {
//         int uid;
//         size_t sz;
//         ss.read((char*)&uid, sizeof(int));
//         ss.read((char*)&sz, sizeof(size_t));
        
//         vector<char> buf(sz);
//         ss.read(buf.data(), sz);

//         Ciphertext ct;
//         stringstream cts(string(buf.begin(), buf.end()));
//         try {
//             ct.load(context, cts);
            
//             lock_guard<mutex> lock(map_mutex);
//             if (user_keys.count(uid)) {
//                 std::copy_n(dummy.data(1), degree * size, ct.data(1));
//             }

//             stringstream out_ss;
//             ct.save(out_ss);
//             string out_str = out_ss.str();

//             resp_ss.write((char*)&uid, sizeof(int));
//             size_t out_sz = out_str.size();
//             resp_ss.write((char*)&out_sz, sizeof(size_t));
//             resp_ss.write(out_str.data(), out_sz);
//         } catch (...) {
//             cerr << "Server: Failed to process ciphertext for user " << uid << endl;
//         }
//     }
//     send_packet(fd, MSG_BATCH_CALC_RESP, my_id, resp_ss.str());
// }

void Server::handle_matrix_batch(const PacketHeader& h, const string& body, int fd) {
    stringstream ss(body);
    int count;
    ss.read((char*)&count, sizeof(int));
    stringstream resp_ss;
    vector<Ciphertext> ciphers;
    



    
    for (int i = 0; i < count; ++i) {
        Plaintext plain;
        encoder->encode(0, get_scale(), plain);
        
        Ciphertext dummy;
        encryptor->encrypt_symmetric(plain,dummy);
        int degree = dummy.poly_modulus_degree();
        int size = dummy.coeff_modulus_size();

        Ciphertext ct;
        ct.load(context, ss);
        
        lock_guard<mutex> lock(map_mutex);
        std::copy_n(dummy.data(1), degree * size, ct.data(1));
        ciphers.push_back(ct);
    }
    
    
    

    // auto compute_linear = [&](int m, int n,const vector<vector<double>>& weights, vector<Ciphertext>& in_vec, vector<Ciphertext>& out_vec) {
    //     out_vec.reserve(n);
    //     for (int j = 0; j < n; ++j) {
    //         Ciphertext accum;
    //         bool first_add = true;
    //         vector<double> ws(MATIRXSLOT,0);
    //         for (int i = 0; i < m; ++i) {
    //             double w = weights[i][j];
    //             if (std::abs(w) < 1e-9) continue;
    //             ws[0] = w;
    //             static Plaintext w_plain;
    //             static bool init = true;
    //             if(init){
    //                 encoder->encode_coff(ws, get_scale(), w_plain);
    //                 init = !init;
    //             }

    //             Ciphertext temp;
    //             evaluator.multiply_plain(in_vec[i], w_plain, temp);
    //             // evaluator.rescale_to_next_inplace(temp); 

    //             if (first_add) {
    //                 accum = temp;
    //                 first_add = false;
    //             } else {
    //                 accum.scale() = temp.scale();
    //                 evaluator.add_inplace(accum, temp);
    //             }
    //         }
    //         if(first_add) { 

    //             Plaintext zero; encoder->encode(0.0, in_vec[0].parms_id(), get_scale(), zero);
    //             encryptor->encrypt_symmetric(zero, accum); 
    //         }
    //         out_vec.push_back(accum);
    //     }
    // };
    auto compute_linear = [&](int m, int n, const vector<vector<double>>& weights, vector<Ciphertext>& in_vec, vector<Ciphertext>& out_vec) {
        // 1.              [j]     
        out_vec.resize(n);

        // 2.      “      ”                  dummy W
        //                              
        Plaintext w_plain_dummy;
        {
            vector<double> dummy_ws(COEFFENCODESLOT, 0.0); //                
            dummy_ws[0] = 1;
            encoder->encode_coff(dummy_ws, get_scale(), w_plain_dummy);
        }

        // 3.    OpenMP   
        // shared:     (in_vec, weights, w_plain_dummy)       (out_vec)
        // private:          (accum, temp, first_add)     
        #pragma omp parallel for
        for (int j = 0; j < n; ++j) {
            Ciphertext accum;
            bool first_add = true;
            
            for (int i = 0; i < m; ++i) {
                //       weights                
                double w = weights[i][j];
                if (std::abs(w) < 1e-9) continue;

                Ciphertext temp;
                
                // 4.           dummy Plaintext     0      
                evaluator.multiply_plain(in_vec[i], w_plain_dummy, temp);
                
                // evaluator.rescale_to_next_inplace(temp); 

                if (first_add) {
                    accum = temp;
                    first_add = false;
                } else {
                    accum.scale() = temp.scale();
                    evaluator.add_inplace(accum, temp);
                }
            }

            if (first_add) { 
                Plaintext zero; 
                encoder->encode(0.0, in_vec[0].parms_id(), get_scale(), zero);
                encryptor->encrypt_symmetric(zero, accum); 
            }

            // 5.              
            out_vec[j] = accum;
        }
    };

    mlp_stage[h.sender_id]++;
    if(mlp_stage[h.sender_id] == 2){
        auto now = std::chrono::system_clock::now();
        std::cout << __FILE__ << ":" << __LINE__ << "\t"<<     std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() << std::endl;
        vector<Ciphertext> enc;
        vector<vector<double>> weights(EMBEDDINGSIZE,vector<double>(EMBEDDINGSIZE,1));
        compute_linear(EMBEDDINGSIZE, EMBEDDINGSIZE, weights, ciphers, enc);
        int total_ct = EMBEDDINGSIZE;
        resp_ss.write((char*)&total_ct, sizeof(int));
        for(int i = 0; i < enc.size(); i++){
            enc[i].save(resp_ss);
        }
         now = std::chrono::system_clock::now();
        std::cout << __FILE__ << ":" << __LINE__ << "\t"<<     std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() << std::endl;
        send_packet(fd, MSG_MLP_SERVER_RESP, my_id, resp_ss.str());
         now = std::chrono::system_clock::now();
        std::cout << __FILE__ << ":" << __LINE__ << "\t"<<     std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() << std::endl;
        return ;
    }
    if(mlp_stage[h.sender_id] == 3){
        vector<Ciphertext> enc;
        vector<vector<double>> weights(EMBEDDINGSIZE,vector<double>(4 * EMBEDDINGSIZE,1));
        compute_linear(EMBEDDINGSIZE, 4 * EMBEDDINGSIZE, weights, ciphers, enc);
        int total_ct = 4 * EMBEDDINGSIZE;
        resp_ss.write((char*)&total_ct, sizeof(int));
        for(int i = 0; i < enc.size(); i++){
            enc[i].save(resp_ss);
        }
        send_packet(fd, MSG_MLP_SERVER_RESP, my_id, resp_ss.str());
        return ;
    }
    if(mlp_stage[h.sender_id] == 4){
        vector<Ciphertext> enc;
        vector<vector<double>> weights(4 * EMBEDDINGSIZE,vector<double>(EMBEDDINGSIZE,1));
        compute_linear(4 * EMBEDDINGSIZE, EMBEDDINGSIZE, weights, ciphers, enc);
        int total_ct = EMBEDDINGSIZE;
        resp_ss.write((char*)&total_ct, sizeof(int));
        for(int i = 0; i < enc.size(); i++){
            enc[i].save(resp_ss);
        }
        send_packet(fd, MSG_MLP_SERVER_RESP, my_id, resp_ss.str());
        return ;
    }
    vector<Ciphertext> enc_q, enc_k, enc_v;
    vector<vector<double>> weights_Q(EMBEDDINGSIZE,vector<double>(EMBEDDINGSIZE,1));
    vector<vector<double>> weights_K(EMBEDDINGSIZE,vector<double>(EMBEDDINGSIZE,1));
    vector<vector<double>> weights_V(EMBEDDINGSIZE,vector<double>(EMBEDDINGSIZE,1));

    compute_linear(EMBEDDINGSIZE, EMBEDDINGSIZE, weights_Q, ciphers, enc_q);
    compute_linear(EMBEDDINGSIZE, EMBEDDINGSIZE, weights_K, ciphers, enc_k);
    compute_linear(EMBEDDINGSIZE, EMBEDDINGSIZE, weights_V, ciphers, enc_v);

    
    vector<Ciphertext> client_share_q, client_share_k, client_share_v;
    vector<Ciphertext> server_share_qk_enc;

    
    this->server_share_qk_plain.clear(); 
    this->server_share_v_plain.clear(); 

    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(1.0, 1.0);
    size_t slots = COEFFENCODESLOT;
    vector<vector<double>> mask_q, mask_k;
    for (int i = 0; i < EMBEDDINGSIZE; ++i) {
        vector<double> m_q(slots, 0.0), m_k(slots, 0.0), m_v(slots, 0.0);
        for(size_t s=0; s<slots; ++s) {
            m_q[s] = 1;//dis(gen);
            m_k[s] = 1;//dis(gen);
            m_v[s] = 0;//dis(gen);
        }
        for(size_t s=TOKENSIZE; s<slots; ++s) {
            m_q[s] = m_q[s % TOKENSIZE];
            m_k[s] = m_k[s % TOKENSIZE];
            m_v[s] = m_v[s % TOKENSIZE];
        }
        mask_q.push_back(m_q);
        mask_k.push_back(m_k);


        this->server_share_v_plain.push_back(m_v);
        this->server_share_q_plain.push_back(m_q);
        this->server_share_k_plain.push_back(m_k);
        Plaintext p_mq, p_mk, p_mv;

        encoder->encode_coff(m_q, get_scale()*get_scale(), p_mq);
        encoder->encode_coff(m_k, get_scale()*get_scale(), p_mk);
        encoder->encode_coff(m_v, get_scale()*get_scale(), p_mv);

        Ciphertext ct_q_prime = enc_q[i];
        evaluator.sub_plain_inplace(ct_q_prime, p_mq);
        client_share_q.push_back(ct_q_prime);

        Ciphertext ct_k_prime = enc_k[i];
        evaluator.sub_plain_inplace(ct_k_prime, p_mk);
        client_share_k.push_back(ct_k_prime);

        Ciphertext ct_v_prime = enc_v[i];
        evaluator.sub_plain_inplace(ct_v_prime, p_mv);
        client_share_v.push_back(ct_v_prime);
    }

        // std::cout << __FILE__ << ":" << __LINE__ << std::endl;

    
    // ---- [  ] BFV        ----
    size_t vec_len = 2 * TOKENSIZE * HEAD;
    size_t total_slots = encoder_sin->slot_count();
    size_t row_size = total_slots / 2;
    int chunks_per_row = std::max((size_t)1, row_size / vec_len);
    int chunks_per_ct = chunks_per_row * 2;

    for(int i = 0; i < MAXCLIENT; i++){
        vector<vector<int64_t>> s_qk;
        for(int j = 0; j < EMBEDDINGSIZE / HEAD; j++){
            vector<int64_t> tmp;
            for(int k = 0; k < TOKENSIZE * HEAD; k++){
                int64_t x = round(server_share_q_plain[j + (k / TOKENSIZE) * (EMBEDDINGSIZE / HEAD) ][(i+STARTID) * TOKENSIZE + k % TOKENSIZE]);
                tmp.push_back(x);
            }
            for(int k = 0; k < TOKENSIZE * HEAD; k++){
                int64_t x = round(server_share_k_plain[j + (k / TOKENSIZE) * (EMBEDDINGSIZE / HEAD) ][(i+STARTID) * TOKENSIZE + k % TOKENSIZE]);
                tmp.push_back(x);
            }
            s_qk.push_back(tmp);
            
            // ==========================================
            // [    :              BFV   ]
            vector<int64_t> packed_tmp(total_slots, 0);
            for (int c = 0; c < chunks_per_ct; ++c) {
                int row = c / chunks_per_row;
                int col = c % chunks_per_row;
                int offset = row * row_size + col * vec_len;
                std::copy(tmp.begin(), tmp.end(), packed_tmp.begin() + offset);
            }

            Plaintext plain;
            encoder_sin->encode(packed_tmp, plain);
            Ciphertext cipher; 
            encryptor_sin->encrypt_symmetric(plain, cipher);
            server_share_qk_enc.push_back(cipher);
        }
    }
    

    int total_ct = client_share_q.size() + client_share_k.size() + client_share_v.size() + server_share_qk_enc.size();
    
    resp_ss.write((char*)&total_ct, sizeof(int));

    for (const auto& ct : client_share_q) ct.save(resp_ss);
    for (const auto& ct : client_share_k) ct.save(resp_ss);
    for (const auto& ct : client_share_v) ct.save(resp_ss);
    for (const auto& ct : server_share_qk_enc) ct.save(resp_ss);

    send_packet(fd, MSG_MLP_SERVER_RESP, my_id, resp_ss.str());
}




void Server::handle_qk_calc(const PacketHeader& h, const string& body, int fd) {
    stringstream ss_in(body);
    
    int packed_ct_num = 0;
    ss_in.read(reinterpret_cast<char*>(&packed_ct_num), sizeof(packed_ct_num));
    if (packed_ct_num <= 0) {
        cerr << "Server: Invalid ciphertext count." << endl;
        return;
    }

    lock_guard<mutex> lock(map_mutex);
    int user_id = h.sender_id;
    vector<vector<int64_t>> tmp(TOKENSIZE);

    // ---- [  ]    BFV      ----
    size_t K_SIZE = TOKENSIZE * HEAD;
    size_t vec_len = 2 * K_SIZE;
    size_t total_slots = encoder_sin->slot_count();
    size_t row_size = total_slots / 2;
    int chunks_per_row = std::max((size_t)1, row_size / vec_len);
    int chunks_per_ct = chunks_per_row * 2;

    for(int p = 0; p < packed_ct_num; p++){
        Ciphertext cipher;
        cipher.load(context_sin, ss_in);
        Plaintext plain;
        decryptor_sin->decrypt(cipher, plain);
        
        vector<int64_t> dec_arr;
        encoder_sin->decode(plain, dec_arr);
        
        //     
        for(int c = 0; c < chunks_per_ct; c++){
            int i = p * chunks_per_ct + c;
            if(i < TOKENSIZE){
                int row = c / chunks_per_row;
                int col = c % chunks_per_row;
                int offset = row * row_size + col * vec_len;
                
                //                   resize         
                //                 
                tmp[i].assign(dec_arr.begin() + offset, dec_arr.begin() + offset + total_slots); 
                
                //                    resize               
                tmp[i].resize(TOKENSIZE * HEAD); 
            }
        }
    }

    // ==========================================
    //                      
    for(int i = 0; i < TOKENSIZE; i++){
        for(int j = 0; j < TOKENSIZE * HEAD; j++){
            tmp[i][j] += tmp[j % TOKENSIZE ][i + j / TOKENSIZE * TOKENSIZE + TOKENSIZE * HEAD];
        }
    }


    int dk = EMBEDDINGSIZE / HEAD;
    int base = user_id * TOKENSIZE;
    
    for(int i = 0; i < EMBEDDINGSIZE; i++){
        int h = i / dk;  //              Head
        for(int j = user_id * TOKENSIZE; j < (user_id + 1) * TOKENSIZE; j++){
            for(int k = user_id * TOKENSIZE; k < (user_id + 1) * TOKENSIZE; k++){
                
                //        Head    + ( Key      )
                int col_idx = h * TOKENSIZE + (k - base); 
                
                tmp[j - base][col_idx] += server_share_k_plain[i][j] * server_share_q_plain[i][k];
            }
        }
    }
    server_share_qk_map[user_id] = tmp;
    if(PRINTTENSOR)print(tmp);
}

// void Server::handle_exp_direct(const PacketHeader& h, const string& body, int fd) {
//     stringstream ss_in(body);

//     int num_ciphertexts = 0;
//     ss_in.read(reinterpret_cast<char*>(&num_ciphertexts), sizeof(num_ciphertexts));

//     if (num_ciphertexts <= 0) {
//         cerr << "Server: Invalid ciphertext count." << endl;
//         return;
//     }

//     stringstream ss_out;
//     ss_out.write(reinterpret_cast<const char*>(&num_ciphertexts), sizeof(num_ciphertexts));

//     lock_guard<mutex> lock(map_mutex);

//     if (!user_keys.count(h.sender_id)) {
//         cerr << "Server: RelinKeys not found for user " << h.sender_id << endl;
//         return;
//     }
//     auto& relin_keys = user_keys[h.sender_id];


    
//     vector<double> flattened_server_shares;
//     size_t total_elements = 0;
//     auto server_share = server_share_qk_map[h.sender_id];
//     if (!server_share.empty()) {
//         for (const auto& row : server_share) {
//             size_t loop_limit = std::min(row.size(), (size_t)TOKENSIZE); 
//             for (size_t i = 0; i < loop_limit; ++i) {
//                 flattened_server_shares.push_back(row[i] / 1000);
//             }
//         }
//         total_elements = flattened_server_shares.size();
//     } else {
//         cerr << "Server: Warning - server_share_qk is empty!" << endl;
//     }

//     double divisor = (double)(1 << EXPITER); 
//     size_t slot_count = encoder_alt->slot_count(); 
//     size_t global_data_idx = 0;
//     cout << "Server: Processing " << num_ciphertexts << " batched ciphertexts..." << endl;
    
//     for (int k = 0; k < num_ciphertexts; ++k) {
//         Ciphertext ct;
//         ct.load(context_alt, ss_in);


//         vector<double> batch_server_share;
        
//         for (size_t i = 0; i < slot_count; ++i) {
//             if (global_data_idx < total_elements) {
//                 double val = flattened_server_shares[global_data_idx] / divisor;
//                 batch_server_share.push_back(val);
//                 global_data_idx++;
//             } else {
//                 batch_server_share.push_back(0.0);
//             }
//         }

//         Plaintext plain_server_share;

//         encoder_alt->encode(batch_server_share, ct.scale(), plain_server_share);


//         evaluator_alt.add_plain_inplace(ct, plain_server_share);
//         for(int i = 0; i < EXPITER; i++){
//             evaluator_alt.square_inplace(ct);              
//             evaluator_alt.relinearize_inplace(ct, relin_keys);
//             evaluator_alt.rescale_to_next_inplace(ct);    
//         }

//         ct.save(ss_out);
//     }
    
//     send_packet(fd, MSG_EXP_DIRECT_SERVER_RESP, my_id, ss_out.str());
//     // cout << "Server: Processed direct request with secret shares for user " << h.sender_id << endl;
// }
void Server::handle_qk_mul_v_direct(const PacketHeader& h, const string& body, int fd) {
    stringstream ss(body);
    vector<Ciphertext> numerators;
    Ciphertext denominator;
    int num_ciphertexts = 0;
    ss.read(reinterpret_cast<char*>(&num_ciphertexts), sizeof(num_ciphertexts));

    for(int i = 0; i < num_ciphertexts; i++){
        Ciphertext numerator;
        numerator.load(context_alt, ss);
        numerators.push_back(numerator);
    }
    denominator.load(context_alt, ss);

    // ---- [  ] BFV        ----
    size_t vec_len = TOKENSIZE * HEAD;
    size_t total_slots = encoder_alt->slot_count();
    size_t row_size = total_slots / 2;
    int chunks_per_row = std::max((size_t)1, row_size / vec_len);
    int chunks_per_ct = chunks_per_row * 2;

    lock_guard<mutex> lock(map_mutex);
    stringstream rs;
    int allnum = num_ciphertexts + num_ciphertexts + EMBEDDINGSIZE / HEAD;
    rs.write(reinterpret_cast<const char*>(&allnum), sizeof(allnum));

    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    // ---- [      ]   BFV           ----
    vector<vector<double>> m_qk(TOKENSIZE, vector<double>(TOKENSIZE * HEAD, 1.0));
    vector<Ciphertext> qk_ciphers;
    
    for(int p = 0; p < num_ciphertexts; p++){
        vector<double> mask_packed(total_slots, 0.0);
        for(int c = 0; c < chunks_per_ct; ++c) {
            int original_idx = p * chunks_per_ct + c;
            if (original_idx < TOKENSIZE) {
                int row = c / chunks_per_row;
                int col = c % chunks_per_row;
                int offset = row * row_size + col * vec_len;
                std::fill(mask_packed.begin() + offset, mask_packed.begin() + offset + vec_len, 1.0);
            }
        }
        Plaintext plain;
        parms_id_type target_parms_id = numerators[p].parms_id();
        encoder_alt->encode(mask_packed, target_parms_id, numerators[p].scale(), plain);
        evaluator_alt.sub_plain_inplace(numerators[p], plain);
        
        Ciphertext cipher;
        encryptor_alt->encrypt_symmetric(plain, cipher); 
        qk_ciphers.push_back(cipher);
        cipher.save(rs);
    }
    for(int i = 0; i < numerators.size(); i++) numerators[i].save(rs);

    // [                    ]
    vector<vector<double>> qkv_share;
    qkv_share.resize(EMBEDDINGSIZE / HEAD);
    for(int i = 0; i < EMBEDDINGSIZE / HEAD; i++) qkv_share[i].resize(HEAD * TOKENSIZE);
    for(int i = 0; i < HEAD; i++){
        for(int j = 0; j < EMBEDDINGSIZE / HEAD; j++){
            for(int k = 0; k < TOKENSIZE; k++){
                for(int m = 0; m < TOKENSIZE; m++){
                    double x = m_qk[m][i * TOKENSIZE + k];
                    double y = server_share_v_plain[i * EMBEDDINGSIZE / HEAD + j][h.sender_id * TOKENSIZE + m];
                    qkv_share[j][i * TOKENSIZE + k] += x * y;
                }
            }
        }
    }
    this->server_share_qkv_map[h.sender_id] = qkv_share;

    using namespace std::chrono;
    auto ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
    
    int outer_loop_size = EMBEDDINGSIZE / HEAD;
    vector<Ciphertext> send_to_client_ciphers(outer_loop_size);

    // ---- [      ]      + BFV        ----
    #pragma omp parallel for
    for(int i = 0; i < outer_loop_size; i++){
        vector<Ciphertext> sum_ciphers(num_ciphertexts);

        for(int p = 0; p < num_ciphertexts; p++){
            vector<double> tmp(total_slots, 0.0);
            for(int c = 0; c < chunks_per_ct; c++){
                int j = p * chunks_per_ct + c;
                if (j < TOKENSIZE) {
                    int row = c / chunks_per_row;
                    int col = c % chunks_per_row;
                    int offset = row * row_size + col * vec_len;

                    for(int k = 0; k < TOKENSIZE * HEAD; k++){
                        double x = this->server_share_v_plain[i][(k / TOKENSIZE) * TOKENSIZE + j];
                        //     
                        tmp[offset + k] = x; 
                    }
                }
            }
            Plaintext plain;
            parms_id_type target_parms_id = numerators[p].parms_id();
            encoder_alt->encode(tmp, target_parms_id, get_scale_alt(), plain);
            
            Ciphertext cipher;
            evaluator_alt.multiply_plain(numerators[p], plain, cipher);
            sum_ciphers[p] = cipher;
        }

        Ciphertext sumup;
        evaluator_alt.add_many(sum_ciphers, sumup);
        // ==============================================================
        //                        
        Ciphertext final_sum = sumup;
        //        "             "
        int actual_valid_chunks = std::min((int)TOKENSIZE, chunks_per_ct);
        int used_cols = std::min(actual_valid_chunks, chunks_per_row);
        // 1.                             
        if (actual_valid_chunks > chunks_per_row) {
            Ciphertext rotated_cols;
            evaluator_alt.rotate_columns(sumup, user_glk_keys[h.sender_id], rotated_cols);
            evaluator_alt.add_inplace(final_sum, rotated_cols);
        }
        // 2.                      8     3     
        int step = 1;
        while (step < used_cols) {
            Ciphertext rotated_rows;
            evaluator_alt.rotate_rows(final_sum, step * vec_len, user_glk_keys[h.sender_id], rotated_rows);
            evaluator_alt.add_inplace(final_sum, rotated_rows);
            step *= 2; //     1, 2, 4, 8      
        }
        
        send_to_client_ciphers[i] = final_sum; 

    }

    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;
    for(int i = 0; i < outer_loop_size; i++){
        send_to_client_ciphers[i].save(rs);
    }
    send_packet(fd, MSG_QK_MUL_V_DIRECT_SERVER_RESP, my_id, rs.str());
    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;
}
void Server::handle_qkv_direct(const PacketHeader& h, const string& body, int fd) {
    stringstream ss(body);
    vector<Ciphertext> cipher_qkv_client;
    Ciphertext denominator;
    int num_ciphertexts = 0;
    ss.read(reinterpret_cast<char*>(&num_ciphertexts), sizeof(num_ciphertexts));

    
    for(int i = 0; i < num_ciphertexts; i++){
        Ciphertext cipher;
        cipher.load(context_alt,ss);
        cipher_qkv_client.push_back(cipher);
    }
        std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() <<   std::endl;

    vector<vector<double>> qkv_share;
    qkv_share.resize(EMBEDDINGSIZE / HEAD);
    for(int i = 0; i < EMBEDDINGSIZE / HEAD; i++)qkv_share[i].resize(HEAD * TOKENSIZE);
    
    for(int i = 0; i < num_ciphertexts; i++){
        Plaintext plain;
        decryptor_alt->decrypt(cipher_qkv_client[i], plain);
        vector<double> part_vec;
        encoder_alt->decode(plain, part_vec, get_scale_alt() * get_scale_alt());
        part_vec.resize(TOKENSIZE * HEAD);
        qkv_share[i] = part_vec;
    }


    for(int i = 0; i < qkv_share.size(); i++){
        for(int j = 0; j < qkv_share[0].size(); j++){
            this->server_share_qkv_map[h.sender_id][i][j] += qkv_share[i][j];
        }
    }
    if(PRINTTENSOR)print(this->server_share_qkv_map[h.sender_id]);
        std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() <<   std::endl;

    // std::cout << __FILE__ << ":" << __LINE__ << std::endl;

}


void Server::handle_erf_direct(const PacketHeader& h, const string& body, int fd) {
    stringstream ss(body);
    


    int num_ciphertexts = 0;
    ss.read(reinterpret_cast<char*>(&num_ciphertexts), sizeof(num_ciphertexts));

        std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    vector<Ciphertext> ct_sins(num_ciphertexts), ct_coss(num_ciphertexts);
    for(int i = 0; i < num_ciphertexts; i++){
        ct_sins[i].load(context_sin, ss);
        ct_coss[i].load(context_sin, ss);
    }

    lock_guard<mutex> lock(map_mutex);
    stringstream rs;

    rs.write(reinterpret_cast<const char*>(&num_ciphertexts), sizeof(num_ciphertexts));
    if(user_shares[h.sender_id].empty() || rounds[h.sender_id] == 0){
        user_shares[h.sender_id].resize(num_ciphertexts);
        for(int i = 0; i < num_ciphertexts; i++)user_shares[h.sender_id][i].resize(encoder_sin->slot_count());
    }
    
    if (user_keys.count(h.sender_id)) {
        double scale = get_scale_sin(); 
        double scale_sq = scale * scale; 

        vector<vector<int64_t>> user_share_sin = user_shares[h.sender_id];
        vector<vector<int64_t>> user_share_cos = user_shares[h.sender_id];

        double coff = sin_coff[rounds[h.sender_id]];

        for (auto& row : user_share_sin) {
            for (auto& val : row) {
                double radian = (double)val / scale_sq; 
                double result_double = coff * scale * std::sin(radian);
                val = static_cast<int64_t>(std::round(result_double));
            }
        }

        for (auto& row : user_share_cos) {
            for (auto& val : row) {
                double radian = (double)val / scale_sq;
                double result_double = coff * scale * std::cos(radian);
                val = static_cast<int64_t>(std::round(result_double));
            }
        }
        // print(user_share_cos);




        // for(int i = 0; i < num_ciphertexts; i++){
        //     // ct_sins[i].save(rs);
        //     Plaintext plain_sin, plain_cos;
        //     encoder_sin->encode(user_share_sin[i], plain_sin);
        //     encoder_sin->encode(user_share_cos[i], plain_cos);
    
        //     Ciphertext term1, term2, ct_result;
        //     evaluator_sin.multiply_plain(ct_sins[i], plain_cos, term1);
        //     evaluator_sin.multiply_plain(ct_coss[i], plain_sin, term2);
        //     evaluator_sin.add(term1, term2, ct_result);
            
        //     if(rounds[h.sender_id] < sin_coff.size() - 1){
        //         thread_local std::mt19937 rng(std::random_device{}()); 
        //         std::uniform_int_distribution<int64_t> dist(-0, 0);
        //         for (auto &val : user_shares[h.sender_id][i]) {
        //             val = dist(rng);
        //         }
                
        //         Plaintext plain_mask;
        //         encoder_sin->encode(user_shares[h.sender_id][i], plain_mask);
        //         evaluator_sin.sub_plain(ct_result, plain_mask, ct_result);
        //         rounds[h.sender_id] += 1;
        //     }else{
        //         rounds[h.sender_id] = 0;
        //         user_shares[h.sender_id][i] = vector<int64_t>(encoder_sin->slot_count(),0);
        //     }
    
        //     ct_result.save(rs);
        // }


        int max_round = sin_coff.size() - 1;
        int initial_round = rounds[h.sender_id];

        


        std::vector<Ciphertext> ct_results(num_ciphertexts);
        #pragma omp parallel for
        for(int i = 0; i < num_ciphertexts; i++){
            Plaintext plain_sin, plain_cos;
            
            encoder_sin->encode(user_share_sin[i], plain_sin);
            encoder_sin->encode(user_share_cos[i], plain_cos);
            Ciphertext term1, term2, ct_result;
            evaluator_sin.multiply_plain(ct_sins[i], plain_cos, term1);
            evaluator_sin.multiply_plain(ct_coss[i], plain_sin, term2);
            evaluator_sin.add(term1, term2, ct_result);
            

            thread_local std::mt19937 rng(std::random_device{}()); 
            std::uniform_int_distribution<int64_t> dist(0, 0); //   :     0,0     -0,0
                
            for (auto &val : user_shares[h.sender_id][i]) {
                val = dist(rng);
            }
            
            Plaintext plain_mask;
            encoder_sin->encode(user_shares[h.sender_id][i], plain_mask);
            evaluator_sin.sub_plain(ct_result, plain_mask, ct_result);



            ct_results[i] = ct_result;
        }
        // 3.               rounds   
        rounds[h.sender_id] = (initial_round + 1) % (max_round + 1);
        // 4.                   rs  
        for(int i = 0; i < num_ciphertexts; i++){
            ct_results[i].save(rs);
        }

        
        send_packet(fd, MSG_ERF_DIRECT_SERVER_RESP, my_id, rs.str());
        // cout << "Server: Processed direct request from " << h.sender_id << endl;
    }
}





void Server::handle_gelu_direct(const PacketHeader& h, const string& body, int fd) {
    stringstream ss(body);
    
    int num_ciphertexts = 0;
    ss.read(reinterpret_cast<char*>(&num_ciphertexts), sizeof(num_ciphertexts));


    vector<Ciphertext> ct_X(num_ciphertexts), ct_Y(num_ciphertexts);
    for(int i = 0; i < num_ciphertexts; i++){
        ct_X[i].load(context_sin, ss);
        ct_Y[i].load(context_sin, ss);
    }

    lock_guard<mutex> lock(map_mutex);
    stringstream rs;
    rs.write(reinterpret_cast<const char*>(&num_ciphertexts), sizeof(num_ciphertexts));

    if(user_shares[h.sender_id].empty()){
        user_shares[h.sender_id].resize(num_ciphertexts);
        for(int i = 0; i < num_ciphertexts; i++) {
            user_shares[h.sender_id][i].resize(encoder_sin->slot_count(), 0);
        }
    }
    
    if (user_keys.count(h.sender_id)) {
        std::vector<Ciphertext> ct_results(num_ciphertexts);

        #pragma omp parallel for
        for(int i = 0; i < num_ciphertexts; i++){
            // 1.          Xs   Ys (   0)
            vector<int64_t> Xs = user_shares[h.sender_id][i]; 
            vector<int64_t> Ys(encoder_sin->slot_count(), 0); 

            Plaintext plain_Xs, plain_Ys;
            encoder_sin->encode(Xs, plain_Xs);
            encoder_sin->encode(Ys, plain_Ys);

            // 2.           : Xc*Ys + Yc*Xs + Xs*Ys
            Ciphertext term1, term2, ct_Z;
            
            //   1: Xc * Ys (     )
            evaluator_sin.multiply_plain(ct_X[i], plain_Ys, term1);

            //   2: Yc * Xs (     )
            evaluator_sin.multiply_plain(ct_Y[i], plain_Xs, term2);

            //   3: Xs * Ys (     )
            vector<int64_t> Xs_Ys(encoder_sin->slot_count(), 0);
            for(size_t j = 0; j < encoder_sin->slot_count(); j++){
                Xs_Ys[j] = Xs[j] * Ys[j]; 
            }
            Plaintext plain_Xs_Ys;
            encoder_sin->encode(Xs_Ys, plain_Xs_Ys);

            //   : ct_Z = term1 + term2 + Xs_Ys
            evaluator_sin.add(term1, term2, ct_Z);
            evaluator_sin.add_plain_inplace(ct_Z, plain_Xs_Ys);

            // 3.             Zs (   0)
            thread_local std::mt19937 rng(std::random_device{}()); 
            std::uniform_int_distribution<int64_t> dist(0, 0); 
                
            vector<int64_t> Zs(encoder_sin->slot_count(), 0);
            for (auto &val : Zs) {
                val = dist(rng);
            }
            
            user_shares[h.sender_id][i] = Zs;
            
            // 4.    Zs
            Plaintext plain_Zs;
            encoder_sin->encode(Zs, plain_Zs);
            evaluator_sin.sub_plain_inplace(ct_Z, plain_Zs);

            ct_results[i] = ct_Z;
        }

        for(int i = 0; i < num_ciphertexts; i++){
            ct_results[i].save(rs);
        }

        send_packet(fd, MSG_GELU_DIRECT_SERVER_RESP, my_id, rs.str());
    }
}

void Server::handle_softmax_direct(const PacketHeader& h, const string& body, int fd) {
    stringstream ss(body);
    


    int num_ciphertexts = 0;
    ss.read(reinterpret_cast<char*>(&num_ciphertexts), sizeof(num_ciphertexts));

    
    vector<Ciphertext> ct_sins(num_ciphertexts), ct_coss(num_ciphertexts);
    for(int i = 0; i < num_ciphertexts; i++){
        ct_sins[i].load(context_sin, ss);
        ct_coss[i].load(context_sin, ss);
    }

    lock_guard<mutex> lock(map_mutex);
    stringstream rs;

    rs.write(reinterpret_cast<const char*>(&num_ciphertexts), sizeof(num_ciphertexts));
    if(user_shares[h.sender_id].empty() || rounds[h.sender_id] == 0){
        user_shares[h.sender_id].resize(num_ciphertexts);
        for(int i = 0; i < num_ciphertexts; i++)user_shares[h.sender_id][i].resize(encoder_sin->slot_count());
    }
    
    if (user_keys.count(h.sender_id)) {
        double scale = get_scale_sin(); 
        double scale_sq = scale * scale; 

        vector<vector<int64_t>> user_share_sin = user_shares[h.sender_id];
        vector<vector<int64_t>> user_share_cos = user_shares[h.sender_id];

        double coff = softmaxcoff[rounds[h.sender_id]];

        for (auto& row : user_share_sin) {
            for (auto& val : row) {
                double radian = (double)val / scale_sq; 
                double result_double = coff * scale * std::sin(radian);
                val = static_cast<int64_t>(std::round(result_double));
            }
        }

        for (auto& row : user_share_cos) {
            for (auto& val : row) {
                double radian = (double)val / scale_sq;
                double result_double = coff * scale * std::cos(radian);
                val = static_cast<int64_t>(std::round(result_double));
            }
        }
        // // print(user_share_cos);
        // for(int i = 0; i < num_ciphertexts; i++){
        //     // ct_sins[i].save(rs);
        //     Plaintext plain_sin, plain_cos;
        //     encoder_sin->encode(user_share_sin[i], plain_sin);
        //     encoder_sin->encode(user_share_cos[i], plain_cos);
    
        //     Ciphertext term1, term2, ct_result;
        //     evaluator_sin.multiply_plain(ct_sins[i], plain_cos, term1);
        //     evaluator_sin.multiply_plain(ct_coss[i], plain_sin, term2);
        //     evaluator_sin.add(term1, term2, ct_result);
            
        //     if(rounds[h.sender_id] < sin_coff.size() - 1){
        //         thread_local std::mt19937 rng(std::random_device{}()); 
        //         std::uniform_int_distribution<int64_t> dist(-0, 0);
        //         for (auto &val : user_shares[h.sender_id][i]) {
        //             val = dist(rng);
        //         }
                
        //         Plaintext plain_mask;
        //         encoder_sin->encode(user_shares[h.sender_id][i], plain_mask);
        //         evaluator_sin.sub_plain(ct_result, plain_mask, ct_result);
        //         rounds[h.sender_id] += 1;
        //     }else{
        //         rounds[h.sender_id] = 0;
        //         user_shares[h.sender_id][i] = vector<int64_t>(encoder_sin->slot_count(),0);
        //     }
    
        //     ct_result.save(rs);
        // }







        int max_round = softmaxcoff.size() - 1;
        int initial_round = rounds[h.sender_id];

        std::vector<Ciphertext> ct_results(num_ciphertexts);

        #pragma omp parallel for
        for(int i = 0; i < num_ciphertexts; i++){
            Plaintext plain_sin, plain_cos;
            
            encoder_sin->encode(user_share_sin[i], plain_sin);
            encoder_sin->encode(user_share_cos[i], plain_cos);

            Ciphertext term1, term2, ct_result;
            evaluator_sin.multiply_plain(ct_sins[i], plain_cos, term1);
            evaluator_sin.multiply_plain(ct_coss[i], plain_sin, term2);
            evaluator_sin.add(term1, term2, ct_result);
            
            int current_round = (initial_round + i) % (max_round + 1);
            
            if(current_round < max_round){
                thread_local std::mt19937 rng(std::random_device{}()); 
                std::uniform_int_distribution<int64_t> dist(0, 0); 
                
                for (auto &val : user_shares[h.sender_id][i]) {
                    val = dist(rng);
                }
                
                Plaintext plain_mask;
                encoder_sin->encode(user_shares[h.sender_id][i], plain_mask);
                evaluator_sin.sub_plain(ct_result, plain_mask, ct_result);
            } else {
                user_shares[h.sender_id][i] = std::vector<int64_t>(encoder_sin->slot_count(), 0);
            }

            ct_results[i] = ct_result;
        }

        rounds[h.sender_id] = (initial_round + num_ciphertexts) % (max_round + 1);

        for(int i = 0; i < num_ciphertexts; i++){
            ct_results[i].save(rs);
        }
        send_packet(fd, MSG_SOFTMAX_DIRECT_SERVER_RESP, my_id, rs.str());
    }
}


void Server::cleanup_client(int fd) {
    lock_guard<mutex> lock(map_mutex);
    for (auto it = node_sockets.begin(); it != node_sockets.end(); ) {
        if (it->second == fd) {
            cout << "Server: Node " << it->first << " disconnected" << endl;
            it = node_sockets.erase(it);
        } else {
            ++it;
        }
    }
}

// void Server::handle_qk_batch_calc(const PacketHeader& h, const string& body, int fd) {
//     stringstream ss(body);
//     int count;

//     ss.read((char*)&count, sizeof(int));
//     stringstream resp_ss;
//     vector<Ciphertext> cipher_qs;
//     vector<Ciphertext> cipher_ks;

//     Ciphertext cipher_zero;
//     int degree;
    
//     for (int i = 0; i < count; ++i) {
//         Plaintext plain;
//         encoder->encode(0, get_scale(), plain);
            
//         Ciphertext dummy;
//         encryptor->encrypt_symmetric(plain,dummy);
//         degree = dummy.poly_modulus_degree();
//         if(i == 0)cipher_zero = dummy;
//         int size = dummy.coeff_modulus_size();
        
//         vector<complex<double>> tmp(degree/2, 0);


//         ss.read((char*)tmp.data(), sizeof(complex<double>) * degree/2);


//         Plaintext c0;
//         encoder->encode(tmp, get_scale(), c0);
//         std::copy_n(c0.data(), degree * size, dummy.data(0));
        

//         {

//                 Ciphertext c = dummy;
//                 Plaintext p;
//                 decryptor->decrypt(c, p);
//                 vector<complex<double>> tmp;
//                 encoder->decode(p, tmp);
//                 for(int j = 0; j < 16; j++){
//                     cout << tmp[j] << " ";
//                 }
//                 cout << endl << endl;
//         }


//         if(i < count/2)cipher_qs.push_back(dummy);
//         else cipher_ks.push_back(dummy);
//     }
//     auto compute_linear = [&](int m, int n,const vector<vector<double>>& weights, vector<Ciphertext>& in_vec, vector<Ciphertext>& out_vec) {
//         out_vec.reserve(n);
//         for (int j = 0; j < n; ++j) {
//             Ciphertext accum;
//             bool first_add = true;
//             vector<double> ws(MATIRXSLOT,0);
//             ws = weights[j];
//             for (int i = 0; i < m; ++i) {
//                 Plaintext w_plain;
//                 encoder->encode(ws, get_scale(), w_plain);

//                 Ciphertext temp;
//                 evaluator.multiply_plain(in_vec[i], w_plain, temp);
//                 // evaluator.rescale_to_next_inplace(temp); 

//                 if (first_add) {
//                     accum = temp;
//                     first_add = false;
//                 } else {
//                     accum.scale() = temp.scale();
//                     evaluator.add_inplace(accum, temp);
//                 }
//             }
//             if(first_add) { 
//                 accum = cipher_zero;
//             }
//             out_vec.push_back(accum);
//         }
//     };
//     vector<Ciphertext> qk;
//     vector<Ciphertext> kq;
//     vector<vector<double>> tmp(EMBEDDINGSIZE,vector<double>(degree/2,1));
//     server_share_q_plain = tmp;
//     server_share_k_plain = tmp;
    
//     compute_linear(EMBEDDINGSIZE,TOKENSIZE, server_share_q_plain, cipher_ks, qk);
//     compute_linear(EMBEDDINGSIZE,TOKENSIZE, server_share_k_plain, cipher_qs, kq);
    
//     // int sz = qk.size();
//     // resp_ss.write((char*)&sz, sizeof(int));

//     // for(int i = 0; i < qk.size(); i++){
//     //     evaluator.add_inplace(qk[i],kq[i]);
//     //     qk[i].save(resp_ss);
//     // }




//     int sz = cipher_ks.size();
//     resp_ss.write((char*)&sz, sizeof(int));

//     for(int i = 0; i < cipher_ks.size(); i++){
//         cipher_ks[i].save(resp_ss);
//     }

//     send_packet(fd, MSG_QK_BATCH_CALC_RESP, my_id, resp_ss.str());

// }
