/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    fully_connected_ping_pong
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Fully connected layer with full-precision accumulation and
--                 argmax class-index output. Seven datapath stages from Read1
--                 through Cmp, including read-delay substages, with six register
--                 boundaries.
--
-- License:        MIT License
--
-- (c) Zhu Wenbo NUS
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module fully_connected_ping_pong #(
        parameter width          = 16,
        parameter FRAC_BITS      = 10,
        parameter IN_F           = 128,
        parameter OUT_F          = 10,
        parameter A_depth_bits   = $clog2(IN_F),
        parameter B_depth_bits   = $clog2(IN_F * OUT_F),
        parameter C_depth_bits   = $clog2(OUT_F),
        parameter RES_depth_bits = 1,
        // Retain the full product and guard bits for the feature sum.
        parameter ACC_WIDTH      = (2 * width) + $clog2(IN_F)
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
        output     [A_depth_bits - 1:0] A_read_address,
        input      [width - 1:0]        A_read_data_out,

        // Weight Memory
        output reg                      B_read_en,
        output     [B_depth_bits - 1:0] B_read_address,
        input      [width - 1:0]        B_read_data_out,

        // Bias Memory
        output reg                      C_read_en,
        output     [C_depth_bits - 1:0] C_read_address,
        input      [width - 1:0]        C_read_data_out,

        // Result Memory
        output                        RES_write_en,
        output [RES_depth_bits - 1:0] RES_write_address,
        output [width - 1:0]          RES_write_data_in
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Parameters and FSM States
    // ---------------------------------------------------------------------------
    localparam NUMBER_OF_OUTPUT_WORDS = 1;
    localparam IDLE                   = 4'b1000;
    localparam COMPUTE                = 4'b0100;
    localparam FLUSH                  = 4'b0010;
    localparam FINISH                 = 4'b0001;

    // ---------------------------------------------------------------------------
    // FSM and Coordinate Counters
    // ---------------------------------------------------------------------------
    reg  [ 3:0]                state = IDLE;
    reg  [ 3:0]                n_state = IDLE;
    wire [$clog2(IN_F) - 1:0]  in_f;
    wire [$clog2(OUT_F) - 1:0] out_f;
    reg                        en_in_f;
    reg                        en_out_f;

    // ---------------------------------------------------------------------------
    // Stage 1: Read1 Signals
    // ---------------------------------------------------------------------------
    reg RES_write_en_Read1;
    reg counter_clear_Read1;
    reg compare_en_Read1;
    reg reset_acc_Read1;
    reg lutram_read_en_Read1;

    // ---------------------------------------------------------------------------
    // Stage 1.1: Read2 Signals
    // ---------------------------------------------------------------------------
    reg                       RES_write_en_Read2;
    reg                       compare_en_Read2;
    reg                       reset_acc_Read2;
    reg                       lutram_read_en_Read2;
    reg [$clog2(IN_F) - 1:0]  in_f_Read2;
    reg [$clog2(OUT_F) - 1:0] out_f_Read2;

    // ---------------------------------------------------------------------------
    // Stage 1.2: Read3 Signals
    // ---------------------------------------------------------------------------
    reg                       RES_write_en_Read3;
    reg                       compare_en_Read3;
    reg                       reset_acc_Read3;
    reg                       lutram_read_en_Read3;
    reg [$clog2(IN_F) - 1:0]  in_f_Read3;
    reg [$clog2(OUT_F) - 1:0] out_f_Read3;

    // ---------------------------------------------------------------------------
    // Stage Mul Signals
    // ---------------------------------------------------------------------------
    reg                        RES_write_en_Mul;
    wire [2 * width - 1:0]     mul_Mul;
    reg                        compare_en_Mul;
    reg                        lutram_read_en_Mul;
    reg  [$clog2(IN_F) - 1:0]  in_f_Mul;
    reg  [$clog2(OUT_F) - 1:0] out_f_Mul;
    reg                        reset_acc_Mul;

    // ---------------------------------------------------------------------------
    // Stage Acc Signals
    // ---------------------------------------------------------------------------
    reg  [2 * width - 1:0]     mul_Acc;
    reg  [width - 1:0]         bias_Acc;
    reg                        RES_write_en_Acc;
    wire [ACC_WIDTH - 1:0]     res_Acc;
    reg                        compare_en_Acc;
    reg  [$clog2(OUT_F) - 1:0] out_f_Acc;
    reg                        reset_acc_Acc;

    // ---------------------------------------------------------------------------
    // Stage Out Signals
    // ---------------------------------------------------------------------------
    reg                        RES_write_en_Out;
    reg  [ACC_WIDTH - 1:0]     res_Out;
    reg  [width - 1:0]         bias_Out;
    wire [ACC_WIDTH - 1:0]     res_biased_Out;
    wire [ACC_WIDTH - 1:0]     aligned_bias_Out;
    reg                        compare_en_Out;
    reg  [$clog2(OUT_F) - 1:0] out_f_Out;
    reg  [ACC_WIDTH - 1:0]     best_val_Out;
    reg  [$clog2(OUT_F) - 1:0] best_idx_Out;

    // ---------------------------------------------------------------------------
    // Stage Cmp Signals
    // ---------------------------------------------------------------------------
    reg                       RES_write_en_Cmp;
    reg [ACC_WIDTH - 1:0]     best_val_Cmp;
    reg [$clog2(OUT_F) - 1:0] best_idx_Cmp;

    // ===========================================================================
    // FUNCTIONAL LOGIC
    // ===========================================================================

    /*-- Interface and Address Wiring --*/
    // Delay the input LUTRAM address to match the weight BRAM output.
    assign A_read_address = in_f_Mul;
    // Weight address: out_f * IN_F + in_f.
    assign B_read_address = (out_f * IN_F) + in_f;
    // Use the matching delayed output-channel coordinate for the bias.
    assign C_read_address = out_f_Mul;

    /*-- FSM State Register --*/
    always @(posedge clk) begin
        state <= n_state;
    end

    /*-- FSM Next State and Control --*/
    always @(*) begin
        n_state = state;
        // Input and bias LUTRAM reads are issued at the Multiply boundary,
        // after their addresses have followed the BRAM control pipeline.
        A_read_en = lutram_read_en_Mul;
        B_read_en = 0;
        C_read_en = lutram_read_en_Mul;
        RES_write_en_Read1 = 0;
        counter_clear_Read1 = 0;
        consumer_frame_done = 1'b0;
        producer_frame_done = 1'b0;
        compare_en_Read1 = 0;
        reset_acc_Read1 = 0;
        lutram_read_en_Read1 = 0;
        en_in_f = 0;
        en_out_f = 0;
        case (state)
            IDLE:
                begin
                    counter_clear_Read1 = 1'b1;
                    if (consumer_ready && producer_ready) begin
                        n_state = COMPUTE;
                    end
                end
            COMPUTE:
                begin
                    B_read_en = 1'b1;
                    lutram_read_en_Read1 = 1'b1;
                    reset_acc_Read1 = (in_f == 0);
                    RES_write_en_Read1 = (in_f == IN_F - 1) && (out_f == OUT_F - 1);
                    // Compare the completed logit after the last input feature.
                    compare_en_Read1 = (in_f == IN_F - 1);
                    en_in_f = 1'b1;
                    en_out_f = en_in_f && (in_f == IN_F - 1);
                    if (en_out_f && (out_f == OUT_F - 1)) begin
                        n_state = FLUSH;
                    end
                end
            FLUSH:
                begin
                    if (RES_write_en && (RES_write_address == NUMBER_OF_OUTPUT_WORDS - 1)) begin
                        n_state = FINISH;
                    end
                end
            FINISH:
                begin
                    consumer_frame_done = 1'b1;
                    producer_frame_done = 1'b1;
                    n_state = IDLE;
                end
        endcase
    end

    /*-- Pipeline Register: Read1/Read2 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Read2 <= 0;
            compare_en_Read2 <= 0;
            lutram_read_en_Read2 <= 0;
            in_f_Read2 <= 0;
            out_f_Read2 <= 0;
            reset_acc_Read2 <= 0;
        end
        else begin
            RES_write_en_Read2 <= RES_write_en_Read1;
            compare_en_Read2 <= compare_en_Read1;
            lutram_read_en_Read2 <= lutram_read_en_Read1;
            in_f_Read2 <= in_f;
            out_f_Read2 <= out_f;
            reset_acc_Read2 <= reset_acc_Read1;
        end
    end

    /*-- Pipeline Register: Read2/Read3 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Read3 <= 0;
            compare_en_Read3 <= 0;
            lutram_read_en_Read3 <= 0;
            in_f_Read3 <= 0;
            out_f_Read3 <= 0;
            reset_acc_Read3 <= 0;
        end
        else begin
            RES_write_en_Read3 <= RES_write_en_Read2;
            compare_en_Read3 <= compare_en_Read2;
            lutram_read_en_Read3 <= lutram_read_en_Read2;
            in_f_Read3 <= in_f_Read2;
            out_f_Read3 <= out_f_Read2;
            reset_acc_Read3 <= reset_acc_Read2;
        end
    end

    /*-- Pipeline Register: Read3/Mul --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Mul <= 0;
            compare_en_Mul <= 0;
            lutram_read_en_Mul <= 0;
            in_f_Mul <= 0;
            out_f_Mul <= 0;
            reset_acc_Mul <= 0;
        end
        else begin
            RES_write_en_Mul <= RES_write_en_Read3;
            compare_en_Mul <= compare_en_Read3;
            lutram_read_en_Mul <= lutram_read_en_Read3;
            in_f_Mul <= in_f_Read3;
            out_f_Mul <= out_f_Read3;
            reset_acc_Mul <= reset_acc_Read3;
        end
    end

    /*-- Stage Mul --*/
    assign mul_Mul = $signed(A_read_data_out) * $signed(B_read_data_out);

    /*-- Pipeline Register: Mul/Acc --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            mul_Acc <= 0;
            RES_write_en_Acc <= 0;
            bias_Acc <= 0;
            compare_en_Acc <= 0;
            out_f_Acc <= 0;
            reset_acc_Acc <= 0;
        end
        else begin
            // Keep the full product precision until the logit is complete.
            mul_Acc <= mul_Mul;
            RES_write_en_Acc <= RES_write_en_Mul;
            // A and C are asynchronous LUTRAM outputs addressed by the
            // registered Multiply-stage coordinates.
            bias_Acc <= C_read_data_out;
            compare_en_Acc <= compare_en_Mul;
            out_f_Acc <= out_f_Mul;
            reset_acc_Acc <= reset_acc_Mul;
        end
    end

    /*-- Stage Acc --*/
    assign res_Acc = reset_acc_Acc ?
                     {{(ACC_WIDTH - 2 * width) {mul_Acc[2 * width - 1]}}, mul_Acc} :
                     $signed(res_Out) + {{(ACC_WIDTH - 2 * width) {mul_Acc[2 * width - 1]}}, mul_Acc};

    /*-- Pipeline Register: Acc/Out --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            res_Out <= 0;
            RES_write_en_Out <= 0;
            bias_Out <= 0;
            compare_en_Out <= 0;
            out_f_Out <= 0;
        end
        else begin
            res_Out <= res_Acc;
            RES_write_en_Out <= RES_write_en_Acc;
            bias_Out <= bias_Acc;
            compare_en_Out <= compare_en_Acc;
            out_f_Out <= out_f_Acc;
        end
    end

    /*-- Stage Out --*/
    // Convert the Q6.10 bias to the accumulator's Q12.20 scale.
    assign aligned_bias_Out = $signed({{(ACC_WIDTH - width) {bias_Out[width - 1]}}, bias_Out}) <<< FRAC_BITS;
    assign res_biased_Out = $signed(res_Out) + aligned_bias_Out;

    /*-- Argmax Selection --*/
    always @(*) begin
        if (compare_en_Out && ((out_f_Out == 0) || ($signed(res_biased_Out) > $signed(best_val_Cmp)))) begin
            best_val_Out = res_biased_Out;
            best_idx_Out = out_f_Out;
        end
        else begin
            best_val_Out = best_val_Cmp;
            best_idx_Out = best_idx_Cmp;
        end
    end

    /*-- Pipeline Register: Out/Cmp --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            best_val_Cmp <= 0;
            best_idx_Cmp <= 0;
            RES_write_en_Cmp <= 0;
        end
        else begin
            best_val_Cmp <= best_val_Out;
            best_idx_Cmp <= best_idx_Out;
            RES_write_en_Cmp <= RES_write_en_Out;
        end
    end

    /*-- Output --*/
    // Zero-extend the winning class index to the output width.
    assign RES_write_data_in = {{(width - $clog2(OUT_F)) {1'b0}}, best_idx_Cmp};
    assign RES_write_en = RES_write_en_Cmp;

    // ===========================================================================
    // MODULE INSTANTIATIONS
    // ===========================================================================

    Counter #(
                .ADDR_WIDTH ($clog2(IN_F)),
                .CNT_INIT   (0),
                .MAX_VAL    (IN_F - 1)
            ) in_f_counter (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_in_f),
                .CNT    (in_f)
            );

    Counter #(
                .ADDR_WIDTH ($clog2(OUT_F)),
                .CNT_INIT   (0),
                .MAX_VAL    (OUT_F - 1)
            ) out_f_counter (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_out_f),
                .CNT    (out_f)
            );

    Counter #(
                .ADDR_WIDTH (RES_depth_bits),
                .CNT_INIT   (0),
                .MAX_VAL    (NUMBER_OF_OUTPUT_WORDS - 1)
            ) RES_Counter (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (RES_write_en),
                .CNT    (RES_write_address)
            );

endmodule
