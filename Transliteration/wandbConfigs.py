class wandbconfig():

    def set_configs(args):

        wandb_configs = {

        'epochs'            :  args.epochs,
        'rnn_type'          :  args.rnn_type,
        'num_layers'        :  args.num_layers,
        'embedding_size'    :  args.embedding_size,
        'hidden_neurons'    :  args.hidden_neurons,
        'batch_size'        :  args.batch_size,
        'dropout'           :  args.dropout,
        'bi_directional'    :  args.bidir,
        'attention'         :  args.attention,
        'learning_rate'     :  args.learn,
        'weight_decay'      :  args.l2

        }

        return wandb_configs
    
    def run_name(wandb_configs):

        bidir = 2 if wandb_configs["bi_directional"] else 1
        attn = "Y" if wandb_configs["attention"] else "N"

        #If dir = 2 it means run is bidirectional and 1 if not
        run_name = "cell_{}_em_{}_dir_{}_attn_{}_e_{}_b_{}_hs_{}".format(
            wandb_configs["rnn_type"],
            wandb_configs["embedding_size"],
            bidir,
            attn,
            wandb_configs["epochs"],
            wandb_configs["batch_size"],
            wandb_configs["hidden_neurons"]
        )

        return run_name
    
    def sweep_name(wandb_configs):

        bidir = 2 if wandb_configs.bi_directional else 1
        attn = "Y" if wandb_configs["attention"] else "N"

        sweep_name = "cell_{}_em_{}_dir_{}_attn_{}_e_{}_b_{}_hs_{}".format(
            wandb_configs.rnn_type,
            wandb_configs.embedding_size,
            bidir,
            attn,
            wandb_configs.epochs,
            wandb_configs.batch_size,
            wandb_configs.hidden_neurons
        )

        return sweep_name
    