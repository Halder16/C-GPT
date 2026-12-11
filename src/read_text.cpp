#include "../include/read_text.h"

#include <fstream>
#include <iostream>
#include <set>

using std::vector;
using std::cout;
using std::endl;
using std::string;
using std::ifstream;
using std::set;
using std::cerr;
using std::unordered_map;
using std::pair;
using std::random_device;
using std::uniform_int_distribution;
using std::mt19937;


const size_t batch_size = 4;
const size_t block_size = 8; 


void TextDataset::read_shi(const string filename, const int num_chars){
    ifstream file(filename);

    //reading file
    if (!file.is_open()) {
        cerr<< "Failed to open file..."<<endl;
        return;
    }

    stuff.resize(num_chars, '\0');

    file.read(stuff.data(), num_chars);
    stuff.resize(file.gcount());

    file.close();

    //building the mapping
    set<char> st;

    for(size_t i=0;i<stuff.size();i++){
        st.insert(stuff[i]);
    }

    vector<char> store(st.begin(), st.end());

    for(size_t i=0;i<store.size();i++){
        stoi[store[i]] = i;
        itos[i] = store[i];
    }
}

vector<int> TextDataset::encode_vocab(const string& str){
    if(stoi.empty()){
        cerr<<"stoi mapping empty, cant encode..."<<endl;
        return {};
    }

    vector<int> res;
    for(size_t i=0;i<str.size();i++){
        res.push_back(stoi[str[i]]);
    }

    return res;
}

string TextDataset::decode_vocab(const vector<int>& arr){
    if(itos.empty()){
        cerr<<"itos empty, cant decode..."<<endl;
        return "";
    }

    string res;
    for(size_t i=0;i<arr.size();i++){
        res.push_back(itos[arr[i]]);
    }

    return res;
}

void TextDataset::data(const float div){
    /*
    encodes the string, and splits the data according to the given div ratio
    */

    if (div <= 0.0f || div >= 1.0f) {
        cerr<<"Split ratio must be between 0 and 1."<<endl;
        return;
    }

    vector<int> encoded = encode_vocab(stuff);
    size_t n = encoded.size()*div;

    train_data.assign(encoded.begin(), encoded.begin()+n); // like this -> [start, end)
    val_data.assign(encoded.begin()+n, encoded.end());
}



pair<vector<vector<int>>, vector<vector<int>>> TextDataset::get_batch(Split split){
    const auto& data = (split == Split::Train) ? train_data : val_data;

    size_t n = data.size();
    uniform_int_distribution<size_t> dist(0, n - block_size - 1);

    vector<vector<int>> X(batch_size, vector<int>(block_size));
    vector<vector<int>> Y(batch_size, vector<int>(block_size));

    for(int j=0;j<batch_size;j++){
        size_t idx = dist(gen); //ix

        for(int i=0;i<block_size;i++){
            X[j][i] = data[idx+i];
            Y[j][i] = data[idx+i+1];
        }
    }


    // temporarily printing just to see
    // for(int b=0;b<batch_size;b++){
    //     vector<int> temp;
    //     for(int t=0;t<block_size;t++){
    //         temp.push_back(X[b][t]);
    //         cout<<"When input is ";
    //         for(size_t k=0;k<temp.size();k++){
    //             cout<<temp[k]<<" ";
    //         }
    //         cout<<", the target is "<<Y[b][t]<<endl;
    //     }
    // }

    return {X,Y};
}



int TextDataset::get_vocab_size(){
    return static_cast<int>(stoi.size());
}



//bigram model
BigramModel::BigramModel(int vocab_size)
    : token_embedding_table(vocab_size, vocab_size),
      vocab_size(vocab_size){
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (int i = 0; i < vocab_size; ++i) {
        for (int j = 0; j < vocab_size; ++j) {
            token_embedding_table(i, j) = dist(weight_gen);
        }
    }
}



vector<vector<vector<float>>> BigramModel::forward(const vector<vector<int>>& idx){
    size_t B = idx.size();
    size_t T = idx[0].size();

    vector<vector<vector<float>>> logits(B, vector<vector<float>> (T, vector<float>(vocab_size)));

    for(size_t b=0;b<B;b++){
        for(size_t t=0;t<T;t++){
            int token_id = idx[b][t];

            for(int v=0;v<vocab_size;v++){
                logits[b][t][v] = token_embedding_table(token_id, v);
            }
        }
    }

    return logits;
}



float BigramModel::batch_cross_entropy(const vector<vector<vector<float>>>& logits, const vector<vector<int>>& targets){
    //
    int B = logits.size();
    int T = logits[0].size();

    float total_loss = 0.0f;

    for(int b=0;b<B;b++){
        for(int t=0;t<T;t++){
            vector<float> probs = softmax(logits[b][t]);
            total_loss += cross_entropy(probs, targets[b][t]);
        }
    }

    return total_loss/(B*T);
}




//for when you do have targets
pair<vector<vector<vector<float>>>, float> BigramModel::forward(const vector<vector<int>>& idx, const vector<vector<int>>& targets){
    size_t B = idx.size();
    size_t T = idx[0].size();

    vector<vector<vector<float>>> logits(B, vector<vector<float>> (T, vector<float>(vocab_size)));

    for(size_t b=0;b<B;b++){
        for(size_t t=0;t<T;t++){
            int token_id = idx[b][t];

            for(int v=0;v<vocab_size;v++){
                logits[b][t][v] = token_embedding_table(token_id, v);
            }
        }
    }

    float loss = batch_cross_entropy(logits, targets);

    return {logits, loss};
}



Matrix BigramModel::backward(const vector<vector<int>>& idx,const vector<vector<int>>& targets,const vector<vector<vector<float>>>& logits) const{
    if (idx.empty() || idx[0].empty()) {
        throw std::invalid_argument("Backward requires a nonempty batch");
    }

    const size_t B = idx.size();
    const size_t T = idx[0].size();

    if (targets.size() != B || logits.size() != B) {
        throw std::invalid_argument("Backward batch dimensions must match");
    }

    Matrix grads(vocab_size, vocab_size); // Fresh zero gradients for this batch.
    const float scale = 1.0f / (static_cast<float>(B) * static_cast<float>(T));

    for (size_t b = 0; b < B; ++b) {
        if (idx[b].size() != T || targets[b].size() != T || logits[b].size() != T) {
            throw std::invalid_argument("Backward sequence dimensions must match");
        }
        for (size_t t = 0; t < T; ++t) {
            const int input = idx[b][t];
            const int target = targets[b][t];
            if (input < 0 || input >= vocab_size || target < 0 || target >= vocab_size ||
                logits[b][t].size() != static_cast<size_t>(vocab_size)) {
                throw std::invalid_argument("Invalid token ID or logits vocabulary dimension");
            }
            auto probs = softmax(logits[b][t]);
            probs[target] -= 1.0f; // Softmax cross-entropy derivative: p - one_hot(target).
            for (int v = 0; v < vocab_size; ++v) {
                grads(input, v) += probs[v] * scale;
            }
        }
    }
    return grads;
}

void BigramModel::step(const Matrix& grads, float learning_rate) {
    if (grads.get_size() != token_embedding_table.get_size()) {
        throw std::invalid_argument("Gradient dimensions must match the embedding table");
    }

    for (int r = 0; r < vocab_size; ++r) {
        for (int c = 0; c < vocab_size; ++c) {
            token_embedding_table(r, c) -= learning_rate * grads(r, c);
        }
    }
}

vector<vector<int>> BigramModel::generate(const vector<vector<int>>& idx, const int max_new_tokens){
    auto generated = idx;

    if (generated.empty()) {
        return generated;
    }

    // forward() expects equally sized, nonempty sequences.
    const size_t T = generated[0].size();
    for (const auto& row : generated) {
        if (row.empty() || row.size() != T) throw std::invalid_argument("Expected nonempty sequences of equal length");
    }

    for (int i = 0; i < max_new_tokens; ++i) {
        auto logits = forward(generated);

        for (size_t b = 0; b < generated.size(); ++b) {
            const auto& last_logits = logits[b].back();
            auto probs = softmax(last_logits);

            std::discrete_distribution<int> sample(probs.begin(), probs.end());

            int next_token = sample(weight_gen);
            generated[b].push_back(next_token);
        }
    }

    return generated;
}



void BigramModel::train(TextDataset& dataset,int max_iters,float learning_rate){
    for (int iter = 0; iter < max_iters; ++iter) {
        auto [X, Y] = dataset.get_batch(Split::Train);
        auto [logits, loss] = forward(X, Y);

        if (iter % 300 == 0) {
            cout << "Step " << iter << " | Loss: " << loss << '\n';
        }

        auto grads = backward(X, Y, logits);
        step(grads, learning_rate);
    }
}



//local testing, holy larp
// int main(){
//     //
//     TextDataset um = TextDataset();
//     um.read_shi("../input.txt",1000);
//     um.data(0.8f);
//     um.get_batch(Split::Train);
// }


/* 
    TODO: put all this into two classes, 1. TextDataset(all the existing functions),
    and 2. BigramModel(that isnt written yet). 
*/
