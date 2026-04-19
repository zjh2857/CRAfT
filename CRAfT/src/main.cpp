#include "../include/p2p.h"
#include <cstdlib>
#include <unistd.h>
#include <cassert>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <omp.h>

using namespace std;

//            /             
long long get_absolute_microseconds() {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        cout << "Usage: ./p2p [ID]" << endl;
        return 1;
    }
    
    int my_id = atoi(argv[1]);
    load_config("config.txt");

    {
        lock_guard<mutex> lock(g_nodes_mutex);
        if (g_nodes.find(my_id) == g_nodes.end()) {
            cout << "Node ID " << my_id << " not found in config" << endl;
            return 1;
        }
    }

    NodeInfo me = g_nodes[my_id];

    if (me.role == 0) {
        // setenv("OMP_NUM_THREADS", "4", 1);
        // omp_set_num_threads(4); //             

        Server s(my_id, me.port);
        s.start();
    }
    else if (me.role == 1) {
        // setenv("OMP_NUM_THREADS", "1", 1);
        // omp_set_num_threads(1);
        Seeder s(my_id, me.port);
        s.start();
    }
    else if (me.role == 2) {
        // setenv("OMP_NUM_THREADS", "1", 1);
        // omp_set_num_threads(1);
        Leecher l(my_id, me.port);
        
        l.connect_all();
        sleep(2); //           TCP       
        l.send_keys();
        sleep(2); //      keys

        vector<vector<double>> matrix(EMBEDDINGSIZE, vector<double> (TOKENSIZE,1));
        assert(matrix.size() == EMBEDDINGSIZE);
        assert(matrix[0].size() == TOKENSIZE);

        // =================  1.        T0  =================
        auto now = std::chrono::system_clock::now();
        time_t current_time = std::chrono::system_clock::to_time_t(now);
        
        //      10            T0
        int sync_interval = 10; 
        time_t target_time = ((current_time / sync_interval) + 1) * sync_interval;
        auto T0 = std::chrono::system_clock::from_time_t(target_time);

        cout << "Node " << my_id << " base sync point (T0) set at epoch: " << target_time << endl;

        //                            5   
        const auto WINDOW = std::chrono::seconds(1); 

        // =================  2.                =================

        //    1
        cout << "Node " << my_id << " waiting for task 1 (send_input_pool)..." << endl;
        std::this_thread::sleep_until(T0);
        cout << "Node " << my_id << " ---> EXECUTING: send_input_pool" << endl;
        long long start_1 = get_absolute_microseconds();
        l.send_input_pool(matrix);
        long long end_1 = get_absolute_microseconds();

        //    2
        cout << "Node " << my_id << " waiting for task 2 (send_softmax_direct_server)..." << endl;
        std::this_thread::sleep_until(T0 + WINDOW * 1);
        cout << "Node " << my_id << " ---> EXECUTING: send_softmax_direct_server" << endl;
        long long start_2 = get_absolute_microseconds();
        l.send_softmax_direct_server();
        l.send_softmax_direct_server();
        l.send_softmax_direct_server();
        l.send_softmax_direct_server();

        long long end_2 = get_absolute_microseconds();

        //    3
        cout << "Node " << my_id << " waiting for task 3 (send_qk_mul_v_direct_server)..." << endl;
        std::this_thread::sleep_until(T0 + WINDOW * 2);
        cout << "Node " << my_id << " ---> EXECUTING: send_qk_mul_v_direct_server" << endl;
        long long start_3 = get_absolute_microseconds();
        l.send_qk_mul_v_direct_server(0.5);
        long long end_3 = get_absolute_microseconds();

        //    4
        cout << "Node " << my_id << " waiting for task 4 (send_mlp_pool 1)..." << endl;
        std::this_thread::sleep_until(T0 + WINDOW * 3);
        cout << "Node " << my_id << " ---> EXECUTING: send_mlp_pool (1)" << endl;
        long long start_4 = get_absolute_microseconds();
        l.send_mlp_pool();
        long long end_4 = get_absolute_microseconds();

        //    5
        cout << "Node " << my_id << " waiting for task 5 (send_mlp_pool 2)..." << endl;
        std::this_thread::sleep_until(T0 + WINDOW * 4);
        cout << "Node " << my_id << " ---> EXECUTING: send_mlp_pool (2)" << endl;
        long long start_5 = get_absolute_microseconds();
        l.send_mlp_pool();
        long long end_5 = get_absolute_microseconds();

        //    6
        cout << "Node " << my_id << " waiting for task 6 (send_erf_direct_server x3)..." << endl;
        std::this_thread::sleep_until(T0 + WINDOW * 5);
        cout << "Node " << my_id << " ---> EXECUTING: send_erf_direct_server (3 times)" << endl;
        long long start_6 = get_absolute_microseconds();
        l.send_erf_direct_server();
        l.send_erf_direct_server();
        l.send_erf_direct_server();
        l.send_gelu_direct_server();

        long long end_6 = get_absolute_microseconds();

        //    7
        cout << "Node " << my_id << " waiting for task 7 (send_mlp_pool 3)..." << endl;
        std::this_thread::sleep_until(T0 + WINDOW * 6);
        cout << "Node " << my_id << " ---> EXECUTING: send_mlp_pool (3)" << endl;
        long long start_7 = get_absolute_microseconds();
        l.send_mlp_pool();
        long long end_7 = get_absolute_microseconds();

        // =================  3.                =================
        auto print_row = [](const string& name, long long s, long long e) {
            cout << std::left << std::setw(15) << name 
                 << " | " << std::setw(16) << s 
                 << " | " << std::setw(16) << e 
                 << " | " << (e - s) << endl;
        };

        cout << "\n========================================================================\n";
        cout << "--- Node " << my_id << " Execution Timestamps (microseconds) ---\n";
        cout << "------------------------------------------------------------------------\n";
        cout << std::left << std::setw(15) << "Function" 
             << " | " << std::setw(16) << "Start (us)" 
             << " | " << std::setw(16) << "End (us)" 
             << " | " << "Duration (us)" << endl;
        cout << "----------------+------------------+------------------+-----------------\n";
        
        print_row("input_pool", start_1, end_1);
        print_row("softmax",        start_2, end_2);
        print_row("qk_mul_v",   start_3, end_3);
        print_row("mlp1",       start_4, end_4);
        print_row("mlp2",       start_5, end_5);
        print_row("erf_3x",     start_6, end_6);
        print_row("mlp3",       start_7, end_7);
        cout << "========================================================================\n";

        cout << "All benchmarks finished, entering sleep." << endl;
        while (true) sleep(10);
    }
    
    return 0;
}