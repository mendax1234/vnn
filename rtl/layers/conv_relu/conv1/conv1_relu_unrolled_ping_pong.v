/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    conv1_relu_unrolled_ping_pong
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Convolution layer 1 with bias addition and ReLU. The
--                 11-stage datapath runs from Read1 through Out2, including
--                 read-delay substages, with 10 register boundaries.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module conv1_relu_unrolled_ping_pong #(
        parameter width          = 16,
        parameter FRAC_BITS      = 10,
        parameter A_depth_bits   = 10,
        parameter B_depth_bits   = 7,
        parameter C_depth_bits   = 3,
        parameter RES_depth_bits = 15,
        parameter OC_DIM         = 32,
        parameter OUT_UNROLL     = 4,
        parameter IN_H           = 32,
        parameter IN_W           = 32,
        parameter K              = 3
    ) (
        // Clock, Reset, and Frame Handshake
        input      clk,
        input      rst,
        input      consumer_ready,      // Upstream input bank is full
        input      producer_ready,      // Downstream output bank is empty
        output reg consumer_frame_done, // Release the input bank
        output reg producer_frame_done, // Commit the output bank

        // Input Memory
        output reg                      A_read_en,
        output reg [A_depth_bits - 1:0] A_read_address,

        // Weight Memory
        output reg                      B_read_en,
        output reg [B_depth_bits - 1:0] B_read_address,

        // Input Memory
        input [width - 1:0] A_read_data_out_0,
        input [width - 1:0] A_read_data_out_1,
        input [width - 1:0] A_read_data_out_2,

        // Weight Memory - Output Lane 0
        input [width - 1:0] B_read_data_out_0_oc0,
        input [width - 1:0] B_read_data_out_1_oc0,
        input [width - 1:0] B_read_data_out_2_oc0,

        // Weight Memory - Output Lane 1
        input [width - 1:0] B_read_data_out_0_oc1,
        input [width - 1:0] B_read_data_out_1_oc1,
        input [width - 1:0] B_read_data_out_2_oc1,

        // Weight Memory - Output Lane 2
        input [width - 1:0] B_read_data_out_0_oc2,
        input [width - 1:0] B_read_data_out_1_oc2,
        input [width - 1:0] B_read_data_out_2_oc2,

        // Weight Memory - Output Lane 3
        input [width - 1:0] B_read_data_out_0_oc3,
        input [width - 1:0] B_read_data_out_1_oc3,
        input [width - 1:0] B_read_data_out_2_oc3,

        // Bias Memory
        (* keep = "true" *)
        output reg                      C_read_en,
        output reg [C_depth_bits - 1:0] C_read_address,
        input      [width - 1:0]        C_read_data_out_oc0,
        input      [width - 1:0]        C_read_data_out_oc1,
        input      [width - 1:0]        C_read_data_out_oc2,
        input      [width - 1:0]        C_read_data_out_oc3,

        // Result Memory
        output                        RES_write_en_even,
        output [RES_depth_bits - 1:0] RES_write_address_even,
        output [width - 1:0]          RES_write_data_in_even,
        output                        RES_write_en_odd,
        output [RES_depth_bits - 1:0] RES_write_address_odd,
        output [width - 1:0]          RES_write_data_in_odd
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Parameters and FSM States
    // ---------------------------------------------------------------------------
    localparam NUMBER_OF_OUTPUT_WORDS = OC_DIM * IN_H * IN_W;
    localparam IDLE                   = 4'b1000;
    localparam COMPUTE                = 4'b0100;
    localparam FLUSH                  = 4'b0010;
    localparam FINISH                 = 4'b0001;

    // ---------------------------------------------------------------------------
    // FSM and Coordinate Counters
    // ---------------------------------------------------------------------------
    reg  [ 3:0]                              state = IDLE;
    reg  [ 3:0]                              n_state = IDLE;
    wire [$clog2(OC_DIM / OUT_UNROLL) - 1:0] oc;
    wire [$clog2(IN_H) - 1:0]                row;
    wire [$clog2(IN_W) - 1:0]                col;
    wire [$clog2(K) - 1:0]                   k_row;
    wire [$clog2(K) - 1:0]                   k_col;
    reg                                      en_k_col;
    reg                                      en_k_row;
    reg                                      en_col;
    reg                                      en_row;
    reg                                      en_oc;

    // ---------------------------------------------------------------------------
    // Stage 1: Read1 Signals
    // ---------------------------------------------------------------------------
    wire [A_depth_bits - 1:0]   A_read_address_Read1;
    wire [B_depth_bits - 1:0]   B_read_address_Read1;
    wire [C_depth_bits - 1:0]   C_read_address_Read1;
    wire [RES_depth_bits - 1:0] res_addr_0_Read1;
    wire [RES_depth_bits - 1:0] res_addr_1_Read1;
    wire [RES_depth_bits - 1:0] res_addr_2_Read1;
    wire [RES_depth_bits - 1:0] res_addr_3_Read1;
    wire                        out_of_bounds_Read1;
    reg                         A_read_en_Read1;
    reg                         B_read_en_Read1;
    reg                         C_read_en_Read1;
    reg                         RES_write_en_Read1;
    reg                         counter_clear_Read1;
    reg                         reset_acc_Read1;

    // ---------------------------------------------------------------------------
    // Stage 1.1: Read2 Signals
    // ---------------------------------------------------------------------------
    reg                        RES_write_en_Read2;
    reg                        reset_acc_Read2;
    reg                        out_of_bounds_Read2;
    reg                        B_read_en_Read2;
    reg                        C_read_en_Read2;
    reg [B_depth_bits - 1:0]   B_read_address_Read2;
    reg [C_depth_bits - 1:0]   C_read_address_Read2;
    reg [RES_depth_bits - 1:0] res_addr_0_Read2;
    reg [RES_depth_bits - 1:0] res_addr_1_Read2;
    reg [RES_depth_bits - 1:0] res_addr_2_Read2;
    reg [RES_depth_bits - 1:0] res_addr_3_Read2;

    // ---------------------------------------------------------------------------
    // Stage 1.2: Read3 Signals
    // ---------------------------------------------------------------------------
    reg                        RES_write_en_Read3;
    reg                        reset_acc_Read3;
    reg                        out_of_bounds_Read3;
    reg                        B_read_en_Read3;
    reg                        C_read_en_Read3;
    reg [B_depth_bits - 1:0]   B_read_address_Read3;
    reg [C_depth_bits - 1:0]   C_read_address_Read3;
    reg [RES_depth_bits - 1:0] res_addr_0_Read3;
    reg [RES_depth_bits - 1:0] res_addr_1_Read3;
    reg [RES_depth_bits - 1:0] res_addr_2_Read3;
    reg [RES_depth_bits - 1:0] res_addr_3_Read3;

    // ---------------------------------------------------------------------------
    // Stage 1.3: Read4 Signals
    // ---------------------------------------------------------------------------
    reg                        RES_write_en_Read4;
    reg                        reset_acc_Read4;
    reg                        out_of_bounds_Read4;
    reg                        B_read_en_Read4;
    reg                        C_read_en_Read4;
    reg [B_depth_bits - 1:0]   B_read_address_Read4;
    reg [C_depth_bits - 1:0]   C_read_address_Read4;
    reg [RES_depth_bits - 1:0] res_addr_0_Read4;
    reg [RES_depth_bits - 1:0] res_addr_1_Read4;
    reg [RES_depth_bits - 1:0] res_addr_2_Read4;
    reg [RES_depth_bits - 1:0] res_addr_3_Read4;

    // ---------------------------------------------------------------------------
    // Stage 1.4: Read5 Signals
    // ---------------------------------------------------------------------------
    reg                         RES_write_en_Read5;
    reg                         reset_acc_Read5;
    reg                         out_of_bounds_Read5;
    reg  [RES_depth_bits - 1:0] res_addr_0_Read5;
    reg  [RES_depth_bits - 1:0] res_addr_1_Read5;
    reg  [RES_depth_bits - 1:0] res_addr_2_Read5;
    reg  [RES_depth_bits - 1:0] res_addr_3_Read5;
    wire [width - 1:0]          padded_A_data_0_Read5;
    wire [width - 1:0]          padded_A_data_1_Read5;
    wire [width - 1:0]          padded_A_data_2_Read5;

    // ---------------------------------------------------------------------------
    // Stage Mul Signals
    // ---------------------------------------------------------------------------

    /*-- Common Signals --*/
    reg                               RES_write_en_Mul;
    reg                               reset_acc_Mul;
    reg        [RES_depth_bits - 1:0] res_addr_0_Mul;
    reg        [RES_depth_bits - 1:0] res_addr_1_Mul;
    reg        [RES_depth_bits - 1:0] res_addr_2_Mul;
    reg        [RES_depth_bits - 1:0] res_addr_3_Mul;
    reg signed [width - 1:0]          padded_A_data_0_Mul;
    reg signed [width - 1:0]          padded_A_data_1_Mul;
    reg signed [width - 1:0]          padded_A_data_2_Mul;

    /*-- Output Lane 0 --*/
    reg  signed [width - 1:0]     B_read_data_0_oc0_Mul;
    reg  signed [width - 1:0]     B_read_data_1_oc0_Mul;
    reg  signed [width - 1:0]     B_read_data_2_oc0_Mul;
    reg  signed [width - 1:0]     C_read_data_oc0_Mul;
    wire        [2 * width - 1:0] mul_0_oc0_Mul;
    wire        [2 * width - 1:0] mul_1_oc0_Mul;
    wire        [2 * width - 1:0] mul_2_oc0_Mul;

    /*-- Output Lane 1 --*/
    reg  signed [width - 1:0]     B_read_data_0_oc1_Mul;
    reg  signed [width - 1:0]     B_read_data_1_oc1_Mul;
    reg  signed [width - 1:0]     B_read_data_2_oc1_Mul;
    reg  signed [width - 1:0]     C_read_data_oc1_Mul;
    wire        [2 * width - 1:0] mul_0_oc1_Mul;
    wire        [2 * width - 1:0] mul_1_oc1_Mul;
    wire        [2 * width - 1:0] mul_2_oc1_Mul;

    /*-- Output Lane 2 --*/
    reg  signed [width - 1:0]     B_read_data_0_oc2_Mul;
    reg  signed [width - 1:0]     B_read_data_1_oc2_Mul;
    reg  signed [width - 1:0]     B_read_data_2_oc2_Mul;
    reg  signed [width - 1:0]     C_read_data_oc2_Mul;
    wire        [2 * width - 1:0] mul_0_oc2_Mul;
    wire        [2 * width - 1:0] mul_1_oc2_Mul;
    wire        [2 * width - 1:0] mul_2_oc2_Mul;

    /*-- Output Lane 3 --*/
    reg  signed [width - 1:0]     B_read_data_0_oc3_Mul;
    reg  signed [width - 1:0]     B_read_data_1_oc3_Mul;
    reg  signed [width - 1:0]     B_read_data_2_oc3_Mul;
    reg  signed [width - 1:0]     C_read_data_oc3_Mul;
    wire        [2 * width - 1:0] mul_0_oc3_Mul;
    wire        [2 * width - 1:0] mul_1_oc3_Mul;
    wire        [2 * width - 1:0] mul_2_oc3_Mul;

    // ---------------------------------------------------------------------------
    // Stage Acc Signals
    // ---------------------------------------------------------------------------

    /*-- Output Lane 0 --*/
    reg  [2 * width - 1:0] mul_0_oc0_Acc;
    reg  [2 * width - 1:0] mul_1_oc0_Acc;
    reg  [2 * width - 1:0] mul_2_oc0_Acc;
    reg  [width - 1:0]     bias_oc0_Acc;
    wire [2 * width - 1:0] spatial_sum_oc0_Acc;
    wire [2 * width - 1:0] res_oc0_Acc;

    /*-- Output Lane 1 --*/
    reg  [2 * width - 1:0] mul_0_oc1_Acc;
    reg  [2 * width - 1:0] mul_1_oc1_Acc;
    reg  [2 * width - 1:0] mul_2_oc1_Acc;
    reg  [width - 1:0]     bias_oc1_Acc;
    wire [2 * width - 1:0] spatial_sum_oc1_Acc;
    wire [2 * width - 1:0] res_oc1_Acc;

    /*-- Output Lane 2 --*/
    reg  [2 * width - 1:0] mul_0_oc2_Acc;
    reg  [2 * width - 1:0] mul_1_oc2_Acc;
    reg  [2 * width - 1:0] mul_2_oc2_Acc;
    reg  [width - 1:0]     bias_oc2_Acc;
    wire [2 * width - 1:0] spatial_sum_oc2_Acc;
    wire [2 * width - 1:0] res_oc2_Acc;

    /*-- Output Lane 3 --*/
    reg  [2 * width - 1:0] mul_0_oc3_Acc;
    reg  [2 * width - 1:0] mul_1_oc3_Acc;
    reg  [2 * width - 1:0] mul_2_oc3_Acc;
    reg  [width - 1:0]     bias_oc3_Acc;
    wire [2 * width - 1:0] spatial_sum_oc3_Acc;
    wire [2 * width - 1:0] res_oc3_Acc;

    /*-- Common Signals --*/
    reg                        RES_write_en_Acc;
    reg                        reset_acc_Acc;
    reg [RES_depth_bits - 1:0] res_addr_0_Acc;
    reg [RES_depth_bits - 1:0] res_addr_1_Acc;
    reg [RES_depth_bits - 1:0] res_addr_2_Acc;
    reg [RES_depth_bits - 1:0] res_addr_3_Acc;

    // ---------------------------------------------------------------------------
    // Stage Bias Signals
    // ---------------------------------------------------------------------------

    /*-- Output Lane 0 --*/
    reg  [2 * width - 1:0] accumulator_oc0_Bias;
    reg  [width - 1:0]     bias_oc0_Bias;
    wire [2 * width - 1:0] aligned_bias_oc0_Bias;
    wire [2 * width - 1:0] res_biased_oc0_Bias;
    wire [width - 1:0]     trunc_oc0_Bias;

    /*-- Output Lane 1 --*/
    reg  [2 * width - 1:0] accumulator_oc1_Bias;
    reg  [width - 1:0]     bias_oc1_Bias;
    wire [2 * width - 1:0] aligned_bias_oc1_Bias;
    wire [2 * width - 1:0] res_biased_oc1_Bias;
    wire [width - 1:0]     trunc_oc1_Bias;

    /*-- Output Lane 2 --*/
    reg  [2 * width - 1:0] accumulator_oc2_Bias;
    reg  [width - 1:0]     bias_oc2_Bias;
    wire [2 * width - 1:0] aligned_bias_oc2_Bias;
    wire [2 * width - 1:0] res_biased_oc2_Bias;
    wire [width - 1:0]     trunc_oc2_Bias;

    /*-- Output Lane 3 --*/
    reg  [2 * width - 1:0] accumulator_oc3_Bias;
    reg  [width - 1:0]     bias_oc3_Bias;
    wire [2 * width - 1:0] aligned_bias_oc3_Bias;
    wire [2 * width - 1:0] res_biased_oc3_Bias;
    wire [width - 1:0]     trunc_oc3_Bias;

    /*-- Common Signals --*/
    reg                        RES_write_en_Bias;
    reg [RES_depth_bits - 1:0] res_addr_0_Bias;
    reg [RES_depth_bits - 1:0] res_addr_1_Bias;
    reg [RES_depth_bits - 1:0] res_addr_2_Bias;
    reg [RES_depth_bits - 1:0] res_addr_3_Bias;

    // ---------------------------------------------------------------------------
    // Stage Relu Signals
    // ---------------------------------------------------------------------------

    /*-- Common Signals --*/
    reg                        RES_write_en_Relu;
    reg [width - 1:0]          data_0_Relu;
    reg [width - 1:0]          data_1_Relu;
    reg [width - 1:0]          data_2_Relu;
    reg [width - 1:0]          data_3_Relu;
    reg [RES_depth_bits - 1:0] res_addr_0_Relu;
    reg [RES_depth_bits - 1:0] res_addr_1_Relu;
    reg [RES_depth_bits - 1:0] res_addr_2_Relu;
    reg [RES_depth_bits - 1:0] res_addr_3_Relu;

    /*-- Output Lane 0 --*/
    wire [width - 1:0] relu_oc0_Relu;

    /*-- Output Lane 1 --*/
    wire [width - 1:0] relu_oc1_Relu;

    /*-- Output Lane 2 --*/
    wire [width - 1:0] relu_oc2_Relu;

    /*-- Output Lane 3 --*/
    wire [width - 1:0] relu_oc3_Relu;

    // ---------------------------------------------------------------------------
    // Stage Out1 Signals
    // ---------------------------------------------------------------------------
    reg                        RES_write_en_Out1;
    reg [width - 1:0]          data_0_Out1;
    reg [width - 1:0]          data_1_Out1;
    reg [width - 1:0]          data_2_Out1;
    reg [width - 1:0]          data_3_Out1;
    reg [RES_depth_bits - 1:0] res_addr_0_Out1;
    reg [RES_depth_bits - 1:0] res_addr_1_Out1;
    reg [RES_depth_bits - 1:0] res_addr_2_Out1;
    reg [RES_depth_bits - 1:0] res_addr_3_Out1;

    // ---------------------------------------------------------------------------
    // Stage Out2 Signals
    // ---------------------------------------------------------------------------
    reg                        RES_write_en_Out2;
    reg [width - 1:0]          data_2_Out2;
    reg [width - 1:0]          data_3_Out2;
    reg [RES_depth_bits - 1:0] res_addr_2_Out2;
    reg [RES_depth_bits - 1:0] res_addr_3_Out2;

    // ===========================================================================
    // FUNCTIONAL LOGIC
    // ===========================================================================

    /*-- Stage Read1 --*/
    assign C_read_address_Read1 = oc;

    /*-- FSM State Register --*/
    always @(posedge clk)
        state <= n_state;

    /*-- FSM Next State and Control --*/
    always @(*) begin
        n_state = state;
        A_read_en_Read1 = 0;
        B_read_en_Read1 = 0;
        C_read_en_Read1 = 0;
        RES_write_en_Read1 = 0;
        counter_clear_Read1 = 0;
        reset_acc_Read1 = 0;
        consumer_frame_done = 0;
        producer_frame_done = 0;
        en_k_col = 0;
        en_k_row = 0;
        en_col = 0;
        en_row = 0;
        en_oc = 0;
        case (state)
            IDLE:
                begin
                    counter_clear_Read1 = 1;
                    if (consumer_ready && producer_ready)
                        n_state = COMPUTE;
                end
            COMPUTE:
                begin
                    A_read_en_Read1 = !out_of_bounds_Read1;
                    B_read_en_Read1 = 1;
                    C_read_en_Read1 = 1;
                    reset_acc_Read1 = (k_row == 0) && (k_col == 0);
                    RES_write_en_Read1 = (k_row == K - 1) && (k_col == K - 1);
                    en_k_col = 1;
                    en_k_row = en_k_col && (k_col == K - 1);
                    en_col = en_k_row && (k_row == K - 1);
                    en_row = en_col && (col == IN_W - 1);
                    en_oc = en_row && (row == IN_H - 1);
                    if (en_oc && (oc == (OC_DIM / OUT_UNROLL) - 1))
                        n_state = FLUSH;
                end
            FLUSH:
                if (RES_write_en_Out2 && (res_addr_3_Out2 == NUMBER_OF_OUTPUT_WORDS - 1))
                    n_state = FINISH;
            FINISH:
                begin
                    consumer_frame_done = 1;
                    producer_frame_done = 1;
                    n_state = IDLE;
                end
        endcase
    end

    // Delay weight and bias LUTRAM addresses to match the input BRAM data.
    /*-- Pipeline Register: Read1/Read2 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            A_read_en <= 0;
            A_read_address <= 0;
            B_read_en_Read2 <= 0;
            C_read_en_Read2 <= 0;
            B_read_address_Read2 <= 0;
            C_read_address_Read2 <= 0;
            RES_write_en_Read2 <= 0;
            out_of_bounds_Read2 <= 0;
            reset_acc_Read2 <= 0;
            res_addr_0_Read2 <= 0;
            res_addr_1_Read2 <= 0;
            res_addr_2_Read2 <= 0;
            res_addr_3_Read2 <= 0;
        end
        else begin
            A_read_en <= A_read_en_Read1;
            A_read_address <= A_read_address_Read1;
            B_read_en_Read2 <= B_read_en_Read1;
            C_read_en_Read2 <= C_read_en_Read1;
            B_read_address_Read2 <= B_read_address_Read1;
            C_read_address_Read2 <= C_read_address_Read1;
            RES_write_en_Read2 <= RES_write_en_Read1;
            out_of_bounds_Read2 <= out_of_bounds_Read1;
            reset_acc_Read2 <= reset_acc_Read1;
            res_addr_0_Read2 <= res_addr_0_Read1;
            res_addr_1_Read2 <= res_addr_1_Read1;
            res_addr_2_Read2 <= res_addr_2_Read1;
            res_addr_3_Read2 <= res_addr_3_Read1;
        end
    end

    /*-- Pipeline Register: Read2/Read3 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Read3 <= 0;
            out_of_bounds_Read3 <= 0;
            reset_acc_Read3 <= 0;
            B_read_en_Read3 <= 0;
            C_read_en_Read3 <= 0;
            B_read_address_Read3 <= 0;
            C_read_address_Read3 <= 0;
            res_addr_0_Read3 <= 0;
            res_addr_1_Read3 <= 0;
            res_addr_2_Read3 <= 0;
            res_addr_3_Read3 <= 0;
        end
        else begin
            RES_write_en_Read3 <= RES_write_en_Read2;
            out_of_bounds_Read3 <= out_of_bounds_Read2;
            reset_acc_Read3 <= reset_acc_Read2;
            B_read_en_Read3 <= B_read_en_Read2;
            C_read_en_Read3 <= C_read_en_Read2;
            B_read_address_Read3 <= B_read_address_Read2;
            C_read_address_Read3 <= C_read_address_Read2;
            res_addr_0_Read3 <= res_addr_0_Read2;
            res_addr_1_Read3 <= res_addr_1_Read2;
            res_addr_2_Read3 <= res_addr_2_Read2;
            res_addr_3_Read3 <= res_addr_3_Read2;
        end
    end

    /*-- Pipeline Register: Read3/Read4 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Read4 <= 0;
            out_of_bounds_Read4 <= 0;
            reset_acc_Read4 <= 0;
            B_read_en_Read4 <= 0;
            C_read_en_Read4 <= 0;
            B_read_address_Read4 <= 0;
            C_read_address_Read4 <= 0;
            res_addr_0_Read4 <= 0;
            res_addr_1_Read4 <= 0;
            res_addr_2_Read4 <= 0;
            res_addr_3_Read4 <= 0;
        end
        else begin
            RES_write_en_Read4 <= RES_write_en_Read3;
            out_of_bounds_Read4 <= out_of_bounds_Read3;
            reset_acc_Read4 <= reset_acc_Read3;
            B_read_en_Read4 <= B_read_en_Read3;
            C_read_en_Read4 <= C_read_en_Read3;
            B_read_address_Read4 <= B_read_address_Read3;
            C_read_address_Read4 <= C_read_address_Read3;
            res_addr_0_Read4 <= res_addr_0_Read3;
            res_addr_1_Read4 <= res_addr_1_Read3;
            res_addr_2_Read4 <= res_addr_2_Read3;
            res_addr_3_Read4 <= res_addr_3_Read3;
        end
    end

    /*-- Pipeline Register: Read4/Read5 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Read5 <= 0;
            out_of_bounds_Read5 <= 0;
            reset_acc_Read5 <= 0;
            B_read_en <= 0;
            C_read_en <= 0;
            B_read_address <= 0;
            C_read_address <= 0;
            res_addr_0_Read5 <= 0;
            res_addr_1_Read5 <= 0;
            res_addr_2_Read5 <= 0;
            res_addr_3_Read5 <= 0;
        end
        else begin
            RES_write_en_Read5 <= RES_write_en_Read4;
            out_of_bounds_Read5 <= out_of_bounds_Read4;
            reset_acc_Read5 <= reset_acc_Read4;
            B_read_en <= B_read_en_Read4;
            C_read_en <= C_read_en_Read4;
            B_read_address <= B_read_address_Read4;
            C_read_address <= C_read_address_Read4;
            res_addr_0_Read5 <= res_addr_0_Read4;
            res_addr_1_Read5 <= res_addr_1_Read4;
            res_addr_2_Read5 <= res_addr_2_Read4;
            res_addr_3_Read5 <= res_addr_3_Read4;
        end
    end

    /*-- Stage Read5 --*/
    assign padded_A_data_0_Read5 = out_of_bounds_Read5 ? {width {1'b0}} : A_read_data_out_0;
    assign padded_A_data_1_Read5 = out_of_bounds_Read5 ? {width {1'b0}} : A_read_data_out_1;
    assign padded_A_data_2_Read5 = out_of_bounds_Read5 ? {width {1'b0}} : A_read_data_out_2;

    /*-- Pipeline Register: Read5/Mul --*/
    // The activation arrives from BRAM while the delayed addresses select the
    // matching asynchronous LUTRAM weights and biases. Capture all operands
    // together at this aligned boundary.
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Mul <= 0;
            reset_acc_Mul <= 0;
            res_addr_0_Mul <= 0;
            res_addr_1_Mul <= 0;
            res_addr_2_Mul <= 0;
            res_addr_3_Mul <= 0;
            padded_A_data_0_Mul <= 0;
            padded_A_data_1_Mul <= 0;
            padded_A_data_2_Mul <= 0;
            B_read_data_0_oc0_Mul <= 0;
            B_read_data_1_oc0_Mul <= 0;
            B_read_data_2_oc0_Mul <= 0;
            B_read_data_0_oc1_Mul <= 0;
            B_read_data_1_oc1_Mul <= 0;
            B_read_data_2_oc1_Mul <= 0;
            B_read_data_0_oc2_Mul <= 0;
            B_read_data_1_oc2_Mul <= 0;
            B_read_data_2_oc2_Mul <= 0;
            B_read_data_0_oc3_Mul <= 0;
            B_read_data_1_oc3_Mul <= 0;
            B_read_data_2_oc3_Mul <= 0;
            C_read_data_oc0_Mul <= 0;
            C_read_data_oc1_Mul <= 0;
            C_read_data_oc2_Mul <= 0;
            C_read_data_oc3_Mul <= 0;
        end
        else begin
            RES_write_en_Mul <= RES_write_en_Read5;
            reset_acc_Mul <= reset_acc_Read5;
            res_addr_0_Mul <= res_addr_0_Read5;
            res_addr_1_Mul <= res_addr_1_Read5;
            res_addr_2_Mul <= res_addr_2_Read5;
            res_addr_3_Mul <= res_addr_3_Read5;
            padded_A_data_0_Mul <= padded_A_data_0_Read5;
            padded_A_data_1_Mul <= padded_A_data_1_Read5;
            padded_A_data_2_Mul <= padded_A_data_2_Read5;
            B_read_data_0_oc0_Mul <= B_read_data_out_0_oc0;
            B_read_data_1_oc0_Mul <= B_read_data_out_1_oc0;
            B_read_data_2_oc0_Mul <= B_read_data_out_2_oc0;
            B_read_data_0_oc1_Mul <= B_read_data_out_0_oc1;
            B_read_data_1_oc1_Mul <= B_read_data_out_1_oc1;
            B_read_data_2_oc1_Mul <= B_read_data_out_2_oc1;
            B_read_data_0_oc2_Mul <= B_read_data_out_0_oc2;
            B_read_data_1_oc2_Mul <= B_read_data_out_1_oc2;
            B_read_data_2_oc2_Mul <= B_read_data_out_2_oc2;
            B_read_data_0_oc3_Mul <= B_read_data_out_0_oc3;
            B_read_data_1_oc3_Mul <= B_read_data_out_1_oc3;
            B_read_data_2_oc3_Mul <= B_read_data_out_2_oc3;
            C_read_data_oc0_Mul <= C_read_data_out_oc0;
            C_read_data_oc1_Mul <= C_read_data_out_oc1;
            C_read_data_oc2_Mul <= C_read_data_out_oc2;
            C_read_data_oc3_Mul <= C_read_data_out_oc3;
        end
    end

    /*-- Stage Mul --*/
    assign mul_0_oc0_Mul = $signed(padded_A_data_0_Mul) * $signed(B_read_data_0_oc0_Mul);
    assign mul_1_oc0_Mul = $signed(padded_A_data_1_Mul) * $signed(B_read_data_1_oc0_Mul);
    assign mul_2_oc0_Mul = $signed(padded_A_data_2_Mul) * $signed(B_read_data_2_oc0_Mul);
    assign mul_0_oc1_Mul = $signed(padded_A_data_0_Mul) * $signed(B_read_data_0_oc1_Mul);
    assign mul_1_oc1_Mul = $signed(padded_A_data_1_Mul) * $signed(B_read_data_1_oc1_Mul);
    assign mul_2_oc1_Mul = $signed(padded_A_data_2_Mul) * $signed(B_read_data_2_oc1_Mul);
    assign mul_0_oc2_Mul = $signed(padded_A_data_0_Mul) * $signed(B_read_data_0_oc2_Mul);
    assign mul_1_oc2_Mul = $signed(padded_A_data_1_Mul) * $signed(B_read_data_1_oc2_Mul);
    assign mul_2_oc2_Mul = $signed(padded_A_data_2_Mul) * $signed(B_read_data_2_oc2_Mul);
    assign mul_0_oc3_Mul = $signed(padded_A_data_0_Mul) * $signed(B_read_data_0_oc3_Mul);
    assign mul_1_oc3_Mul = $signed(padded_A_data_1_Mul) * $signed(B_read_data_1_oc3_Mul);
    assign mul_2_oc3_Mul = $signed(padded_A_data_2_Mul) * $signed(B_read_data_2_oc3_Mul);

    /*-- Pipeline Register: Mul/Acc --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            mul_0_oc0_Acc <= 0;
            mul_1_oc0_Acc <= 0;
            mul_2_oc0_Acc <= 0;
            mul_0_oc1_Acc <= 0;
            mul_1_oc1_Acc <= 0;
            mul_2_oc1_Acc <= 0;
            mul_0_oc2_Acc <= 0;
            mul_1_oc2_Acc <= 0;
            mul_2_oc2_Acc <= 0;
            mul_0_oc3_Acc <= 0;
            mul_1_oc3_Acc <= 0;
            mul_2_oc3_Acc <= 0;
            RES_write_en_Acc <= 0;
            reset_acc_Acc <= 0;
            bias_oc0_Acc <= 0;
            res_addr_0_Acc <= 0;
            bias_oc1_Acc <= 0;
            res_addr_1_Acc <= 0;
            bias_oc2_Acc <= 0;
            res_addr_2_Acc <= 0;
            bias_oc3_Acc <= 0;
            res_addr_3_Acc <= 0;
        end
        else begin
            mul_0_oc0_Acc <= mul_0_oc0_Mul;
            mul_1_oc0_Acc <= mul_1_oc0_Mul;
            mul_2_oc0_Acc <= mul_2_oc0_Mul;
            mul_0_oc1_Acc <= mul_0_oc1_Mul;
            mul_1_oc1_Acc <= mul_1_oc1_Mul;
            mul_2_oc1_Acc <= mul_2_oc1_Mul;
            mul_0_oc2_Acc <= mul_0_oc2_Mul;
            mul_1_oc2_Acc <= mul_1_oc2_Mul;
            mul_2_oc2_Acc <= mul_2_oc2_Mul;
            mul_0_oc3_Acc <= mul_0_oc3_Mul;
            mul_1_oc3_Acc <= mul_1_oc3_Mul;
            mul_2_oc3_Acc <= mul_2_oc3_Mul;
            RES_write_en_Acc <= RES_write_en_Mul;
            reset_acc_Acc <= reset_acc_Mul;
            bias_oc0_Acc <= C_read_data_oc0_Mul;
            res_addr_0_Acc <= res_addr_0_Mul;
            bias_oc1_Acc <= C_read_data_oc1_Mul;
            res_addr_1_Acc <= res_addr_1_Mul;
            bias_oc2_Acc <= C_read_data_oc2_Mul;
            res_addr_2_Acc <= res_addr_2_Mul;
            bias_oc3_Acc <= C_read_data_oc3_Mul;
            res_addr_3_Acc <= res_addr_3_Mul;
        end
    end

    /*-- Stage Acc --*/
    assign spatial_sum_oc0_Acc = $signed(mul_0_oc0_Acc) + $signed(mul_1_oc0_Acc) + $signed(mul_2_oc0_Acc);
    assign spatial_sum_oc1_Acc = $signed(mul_0_oc1_Acc) + $signed(mul_1_oc1_Acc) + $signed(mul_2_oc1_Acc);
    assign spatial_sum_oc2_Acc = $signed(mul_0_oc2_Acc) + $signed(mul_1_oc2_Acc) + $signed(mul_2_oc2_Acc);
    assign spatial_sum_oc3_Acc = $signed(mul_0_oc3_Acc) + $signed(mul_1_oc3_Acc) + $signed(mul_2_oc3_Acc);
    assign res_oc0_Acc = reset_acc_Acc ?
                         spatial_sum_oc0_Acc :
                         $signed(spatial_sum_oc0_Acc) + $signed(accumulator_oc0_Bias);
    assign res_oc1_Acc = reset_acc_Acc ?
                         spatial_sum_oc1_Acc :
                         $signed(spatial_sum_oc1_Acc) + $signed(accumulator_oc1_Bias);
    assign res_oc2_Acc = reset_acc_Acc ?
                         spatial_sum_oc2_Acc :
                         $signed(spatial_sum_oc2_Acc) + $signed(accumulator_oc2_Bias);
    assign res_oc3_Acc = reset_acc_Acc ?
                         spatial_sum_oc3_Acc :
                         $signed(spatial_sum_oc3_Acc) + $signed(accumulator_oc3_Bias);

    /*-- Pipeline Register: Acc/Bias --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            accumulator_oc0_Bias <= 0;
            bias_oc0_Bias <= 0;
            res_addr_0_Bias <= 0;
            accumulator_oc1_Bias <= 0;
            bias_oc1_Bias <= 0;
            res_addr_1_Bias <= 0;
            accumulator_oc2_Bias <= 0;
            bias_oc2_Bias <= 0;
            res_addr_2_Bias <= 0;
            accumulator_oc3_Bias <= 0;
            bias_oc3_Bias <= 0;
            res_addr_3_Bias <= 0;
            RES_write_en_Bias <= 0;
        end
        else begin
            accumulator_oc0_Bias <= res_oc0_Acc;
            bias_oc0_Bias <= bias_oc0_Acc;
            res_addr_0_Bias <= res_addr_0_Acc;
            accumulator_oc1_Bias <= res_oc1_Acc;
            bias_oc1_Bias <= bias_oc1_Acc;
            res_addr_1_Bias <= res_addr_1_Acc;
            accumulator_oc2_Bias <= res_oc2_Acc;
            bias_oc2_Bias <= bias_oc2_Acc;
            res_addr_2_Bias <= res_addr_2_Acc;
            accumulator_oc3_Bias <= res_oc3_Acc;
            bias_oc3_Bias <= bias_oc3_Acc;
            res_addr_3_Bias <= res_addr_3_Acc;
            RES_write_en_Bias <= RES_write_en_Acc;
        end
    end

    /*-- Stage Bias --*/
    assign aligned_bias_oc0_Bias = $signed(bias_oc0_Bias) << FRAC_BITS;
    assign aligned_bias_oc1_Bias = $signed(bias_oc1_Bias) << FRAC_BITS;
    assign aligned_bias_oc2_Bias = $signed(bias_oc2_Bias) << FRAC_BITS;
    assign aligned_bias_oc3_Bias = $signed(bias_oc3_Bias) << FRAC_BITS;
    assign res_biased_oc0_Bias = $signed(accumulator_oc0_Bias) + aligned_bias_oc0_Bias;
    assign res_biased_oc1_Bias = $signed(accumulator_oc1_Bias) + aligned_bias_oc1_Bias;
    assign res_biased_oc2_Bias = $signed(accumulator_oc2_Bias) + aligned_bias_oc2_Bias;
    assign res_biased_oc3_Bias = $signed(accumulator_oc3_Bias) + aligned_bias_oc3_Bias;
    assign trunc_oc0_Bias = res_biased_oc0_Bias[width + FRAC_BITS - 1:FRAC_BITS];
    assign trunc_oc1_Bias = res_biased_oc1_Bias[width + FRAC_BITS - 1:FRAC_BITS];
    assign trunc_oc2_Bias = res_biased_oc2_Bias[width + FRAC_BITS - 1:FRAC_BITS];
    assign trunc_oc3_Bias = res_biased_oc3_Bias[width + FRAC_BITS - 1:FRAC_BITS];

    /*-- Pipeline Register: Bias/Relu --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Relu <= 0;
            data_0_Relu <= 0;
            res_addr_0_Relu <= 0;
            data_1_Relu <= 0;
            res_addr_1_Relu <= 0;
            data_2_Relu <= 0;
            res_addr_2_Relu <= 0;
            data_3_Relu <= 0;
            res_addr_3_Relu <= 0;
        end
        else begin
            RES_write_en_Relu <= RES_write_en_Bias;
            data_0_Relu <= trunc_oc0_Bias;
            res_addr_0_Relu <= res_addr_0_Bias;
            data_1_Relu <= trunc_oc1_Bias;
            res_addr_1_Relu <= res_addr_1_Bias;
            data_2_Relu <= trunc_oc2_Bias;
            res_addr_2_Relu <= res_addr_2_Bias;
            data_3_Relu <= trunc_oc3_Bias;
            res_addr_3_Relu <= res_addr_3_Bias;
        end
    end

    /*-- Stage Relu --*/
    assign relu_oc0_Relu = data_0_Relu[width - 1] ? {width {1'b0}} : data_0_Relu;
    assign relu_oc1_Relu = data_1_Relu[width - 1] ? {width {1'b0}} : data_1_Relu;
    assign relu_oc2_Relu = data_2_Relu[width - 1] ? {width {1'b0}} : data_2_Relu;
    assign relu_oc3_Relu = data_3_Relu[width - 1] ? {width {1'b0}} : data_3_Relu;

    /*-- Pipeline Register: Relu/Out1 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Out1 <= 0;
            data_0_Out1 <= 0;
            res_addr_0_Out1 <= 0;
            data_1_Out1 <= 0;
            res_addr_1_Out1 <= 0;
            data_2_Out1 <= 0;
            res_addr_2_Out1 <= 0;
            data_3_Out1 <= 0;
            res_addr_3_Out1 <= 0;
        end
        else begin
            RES_write_en_Out1 <= RES_write_en_Relu;
            data_0_Out1 <= relu_oc0_Relu;
            res_addr_0_Out1 <= res_addr_0_Relu;
            data_1_Out1 <= relu_oc1_Relu;
            res_addr_1_Out1 <= res_addr_1_Relu;
            data_2_Out1 <= relu_oc2_Relu;
            res_addr_2_Out1 <= res_addr_2_Relu;
            data_3_Out1 <= relu_oc3_Relu;
            res_addr_3_Out1 <= res_addr_3_Relu;
        end
    end

    /*-- Pipeline Register: Out1/Out2 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Out2 <= 0;
            data_2_Out2 <= 0;
            res_addr_2_Out2 <= 0;
            data_3_Out2 <= 0;
            res_addr_3_Out2 <= 0;
        end
        else begin
            RES_write_en_Out2 <= RES_write_en_Out1;
            data_2_Out2 <= data_2_Out1;
            res_addr_2_Out2 <= res_addr_2_Out1;
            data_3_Out2 <= data_3_Out1;
            res_addr_3_Out2 <= res_addr_3_Out1;
        end
    end

    /*-- Output --*/
    // Serialize two output-channel pairs into the two producer write ports.
    assign RES_write_en_even = RES_write_en_Out1 | RES_write_en_Out2;
    assign RES_write_en_odd = RES_write_en_even;
    assign RES_write_address_even = RES_write_en_Out1 ? res_addr_0_Out1 : res_addr_2_Out2;
    assign RES_write_address_odd = RES_write_en_Out1 ? res_addr_1_Out1 : res_addr_3_Out2;
    assign RES_write_data_in_even = RES_write_en_Out1 ? data_0_Out1 : data_2_Out2;
    assign RES_write_data_in_odd = RES_write_en_Out1 ? data_1_Out1 : data_3_Out2;

    // ===========================================================================
    // MODULE INSTANTIATIONS
    // ===========================================================================

    Counter #(
                .ADDR_WIDTH ($clog2(K)),
                .CNT_INIT   (0),
                .MAX_VAL    (K - 1)
            ) k_col_counter (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_k_col),
                .CNT    (k_col)
            );

    Counter #(
                .ADDR_WIDTH ($clog2(K)),
                .CNT_INIT   (0),
                .MAX_VAL    (K - 1)
            ) k_row_counter (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_k_row),
                .CNT    (k_row)
            );

    Counter #(
                .ADDR_WIDTH ($clog2(IN_W)),
                .CNT_INIT   (0),
                .MAX_VAL    (IN_W - 1)
            ) col_counter (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_col),
                .CNT    (col)
            );

    Counter #(
                .ADDR_WIDTH ($clog2(IN_H)),
                .CNT_INIT   (0),
                .MAX_VAL    (IN_H - 1)
            ) row_counter (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_row),
                .CNT    (row)
            );

    Counter #(
                .ADDR_WIDTH ($clog2(OC_DIM / OUT_UNROLL)),
                .CNT_INIT   (0),
                .MAX_VAL    ((OC_DIM / OUT_UNROLL) - 1)
            ) oc_counter (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_oc),
                .CNT    (oc)
            );

    conv1_input_agu #(
                        .ADDR_WIDTH (A_depth_bits),
                        .IN_H       (IN_H),
                        .IN_W       (IN_W),
                        .K          (K),
                        .PAD        (1)
                    ) image_address_gen (
                        .row            (row),
                        .col            (col),
                        .k_row          (k_row),
                        .k_col          (k_col),
                        .A_read_address (A_read_address_Read1),
                        .out_of_bounds  (out_of_bounds_Read1)
                    );

    conv1_weight_agu #(
                         .ADDR_WIDTH    (B_depth_bits),
                         .OC_DIM        (OC_DIM),
                         .K             (K),
                         .OUTPUT_UNROLL (OUT_UNROLL)
                     ) weight_address_gen (
                         .oc             (oc),
                         .k_row          (k_row),
                         .k_col          (k_col),
                         .B_read_address (B_read_address_Read1)
                     );

    conv1_res_agu #(
                      .ADDR_WIDTH    (RES_depth_bits),
                      .OC_DIM        (OC_DIM),
                      .IN_H          (IN_H),
                      .IN_W          (IN_W),
                      .OUTPUT_UNROLL (OUT_UNROLL)
                  ) res_address_gen (
                      .oc                  (oc),
                      .row                 (row),
                      .col                 (col),
                      .RES_write_address_0 (res_addr_0_Read1),
                      .RES_write_address_1 (res_addr_1_Read1),
                      .RES_write_address_2 (res_addr_2_Read1),
                      .RES_write_address_3 (res_addr_3_Read1)
                  );

endmodule
