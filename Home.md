#Plain old LSTM code, explained. (polstm.q)

LSTM - Long, short-term memory. A flavour of recurrent neural networks, modified in order to beat the vanishing gradient problem. Simply put, as the derivative of error/loss gets passed back through the neural network(back-propagation), multiplication occurs at each step. And with each multiplication, the gradient/derivative shrinks, rendering it useless beyond a point. 
Here is a step-by-step breakup of the code implementing a LSTM. The test cae in question is the following - given a sequence of text, predict the next character in the sequence. Roughly, the LSTM does this as follows :  
- For each (one-hot encoded) character, calculate the loss of prediction against a target (the **next** character in the sequence, also one-hot encoded)
- Back-propagate the error derivative into the neural net, to adjust weights, and continue. 

/// Goes from 0 to T, notion of time, in the LSTM, sequence, unfolding as many MLPs

The above was a bird's-eye view of what happens, from start to finish. Now to delve into the gory internals of what happens inside the model, specifically the LSTM. 

Viewing the LSTM as a machine, here are the nuts and bolts:
- Input layer. This layer accepts inputs into the LSTM, typically a one-hot encoded character array, a word embedding vector for NLP applications. The dimension of this layer is usually (1Xn), n being the vocabulary size, or length of the embedding vector. 
Inside the code, this is defined as follows:
        TXT:
       
        / calculate VOCAB_SIZE
        / Read text input - shakespearean text
        k:read0 `:cmplshake.txt;
        / Remove multiple spaces, only one space.
        cleanText:{x where(or)':[not " "=x]};
        TXT:" " sv cleanText over 'k;
        VOCAB_SIZE:count CHARS: distinct TXT;
        INPUT:INPUT,'(CHARS?INPUT);
        / T is a counter, from 0 to count(INPUT)
        / Start sending batches of chars to the LSTM
        SEQLEN:25;
        / P increases as loop proceeds
        P:0;
        INPUT:TXT[P+til SEQLEN];
        XS::raze (1,VOCAB_SIZE)#0;
        XS[INPUT[T][1]]:1; 





