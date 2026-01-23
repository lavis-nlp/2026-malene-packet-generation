import os
import random
import shutil
import pandas as pd
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation

from flowgeneration.data.converters import pcap_to_pcap


def create_discrimination_from_dirs(dir_real: str, dir_generated: str, output_dir: str, amount: int):
    # Ensure output exists
    os.makedirs(output_dir, exist_ok=True)

    # Get list of matching PCAP files
    files_real = [
        os.path.abspath(os.path.join(dir_real, f))
        for f in os.listdir(dir_real)
        if f.endswith(".pcap")
    ]

    files_generated = [
        os.path.abspath(os.path.join(dir_generated, f))
        for f in os.listdir(dir_generated)
        if f.endswith(".pcap")
    ]
    # print(files_real)
    # print(files_generated)

    if len(files_real) < amount / 2 or len(files_generated) < amount / 2:
        raise ValueError("Not enough files to pick from.")

    chosen_real = random.sample(files_real, amount // 2)
    chosen_generated = random.sample(files_generated, amount // 2)

    create_discrimination_test(
        chosen_real=chosen_real,
        chosen_generated=chosen_generated,
        output_dir=output_dir,
    )


# data = {
#     "generated_flow_path": filepaths_generated,
#     "original_flow_path": filepaths_original,
#     "label": labels,
# }
def create_discrimination_test_from_metadata(metadata_path: str, output_dir: str, amount: int):
    df = pd.read_csv(metadata_path)

    files_generated = [
        os.path.abspath(path) for path in
        df["generated_flow_path"].tolist()
    ]
    files_real = [
        os.path.abspath(path) for path in
        df["original_flow_path"].tolist()
    ]

    if len(files_real) < amount / 2 or len(files_generated) < amount / 2:
        raise ValueError("Not enough files to pick from.")

    chosen_real = random.sample(files_real, amount // 2)
    chosen_generated = random.sample(files_generated, amount // 2)

    create_discrimination_test(
        chosen_real=chosen_real,
        chosen_generated=chosen_generated,
        output_dir=output_dir,
    )

def create_discrimination_test(chosen_real, chosen_generated, output_dir):
    unprocessed_dir = os.path.join(output_dir, "unprocessed")
    os.makedirs(unprocessed_dir, exist_ok=True)

    if len(chosen_real) != len(chosen_generated):
        raise ValueError("chosen_real and chosen_generated must have the same length.")

    solutions = []
    for file_path in chosen_real:
        solutions.append({
            "filepath": file_path,
            "label": "real",
        })

    for file_path in chosen_generated:
        solutions.append({
            "filepath": file_path,
            "label": "generated",
        })

    # Shuffle solutions
    random.shuffle(solutions)

    # Copy files to output and update solutions with new path
    for i, item in enumerate(solutions):
        src_path = item["filepath"]
        filename_new = f"{i+1}.pcap"
        dest_path = os.path.join(output_dir, filename_new)
        pcap_to_pcap(src_path, dest_path, filter_duplicates=True)
        item["filepath_new"] = dest_path
        item["filename_new"] = filename_new

        # Copy to unprocessed dir as well
        # filename_orig = os.path.basename(src_path)
        dest_path_unprocessed = os.path.join(unprocessed_dir, filename_new)
        shutil.copy2(src_path, dest_path_unprocessed)


    # Save solutions CSV
    df = pd.DataFrame(solutions)
    df.to_csv(os.path.join(output_dir, "solutions.csv"), index=False)

    # Create Excel file with dropdowns
    wb = Workbook()
    ws = wb.active
    ws.title = "Discrimination Test"

    ws.append(["Dateiname", "Auswählen", "Kommentar"])

    # Data validation dropdown: A or B
    dv = DataValidation(type="list", formula1='"Echt,Wahrscheinlich Echt, Wahrscheinlich Generiert, Generiert"', allow_blank=True)

    for row, item in enumerate(solutions, start=2):
        ws.cell(row=row, column=1).value = item["filename_new"]

        # Add dropdown to "Choose" column
        cell = ws.cell(row=row, column=2)
        dv.add(cell)

    ws.add_data_validation(dv)

    excel_path = os.path.join(output_dir, "discrimination_test.xlsx")
    wb.save(excel_path)

    print(f"Done! Output stored in: {output_dir}")



if __name__ == "__main__":

# def create_ab_test(dir1, dir2, output_dir, amount):
    # dir_real = "bayesian_network_flow_results_payload/tshark-cic-ids-2017/real_flows/"
    # dir_generated = "bayesian_network_flow_results_payload/tshark-cic-ids-2017/generated_flows/"
    # output_dir = "bayesian_network_flow_results_payload/tshark-cic-ids-2017/discrimination_test/"
    metadata_file = "/data/hiwi/hschw001/flowvisualization/bayesian_network_generation/cic-ids-2017-tcp_only-3000_flows/metadata.csv"
    output_dir = "discrimination_tests/bayes_tcp_only_cic/"
    amount = 200

    create_discrimination_test_from_metadata(
        metadata_path=metadata_file,
        output_dir=output_dir,
        amount=amount,
    )
    # create_discrimination_from_dirs(
    #     dir_real=dir_real,
    #     dir_generated=dir_generated,
    #     output_dir=output_dir,
    #     amount=amount,
    # )

