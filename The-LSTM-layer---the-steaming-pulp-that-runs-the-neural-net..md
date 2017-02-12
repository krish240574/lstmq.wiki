The LSTM layer does the following:
- At step t, based on the output of the LSTM later at time t, computes output(LSTMH)
- Updates cell states(LSTMT), using values computed for input, output and forget gates.

Here is how the values for the input, output and forget gate values are calculated:

        LSTMFW[]
            / This computation for step T depends on LSTMH[T-1]
            T:LSTMT;  H:"f"$LSTMH[T-1];
            / Calculate input gate value 
            / LWH is initialized as follows: LWH:((HSZ,HSZ)#SAMPLER[MASTER;1000];
            / HSZ - hidden layer size. SAMPLER[] samples from a Gaussian distribution of mean 0 stdev 1.0
            ki:sigmoid[((LWH[0]$H)+(LWX[0]$XT)+LB[0])];
