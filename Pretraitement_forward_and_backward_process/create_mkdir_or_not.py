# -*- coding: utf-8 -*-
"""
Created on Wed Apr 24 09:55:40 2024

@author: Acta
"""

import os
import shutil

def create_mkdir_or_not_0(Liste_chemin):
   for chemin_dossier in   Liste_chemin :
       if os.path.exists(chemin_dossier ):
           shutil.rmtree(chemin_dossier  )
           os.mkdir(chemin_dossier ) 
       else: 
           os.mkdir(chemin_dossier)

def create_mkdir_or_not(Liste_chemin):
   for chemin_dossier in   Liste_chemin :
       if os.path.exists(chemin_dossier ):
           pass
       else: 
           os.mkdir(chemin_dossier)

# def create_mkdir_or_not(Liste_chemin):
#     for chemin_dossier in Liste_chemin:
#         if os.path.exists(chemin_dossier):
#             try:
#                 # Parcours des fichiers/dossiers pour les supprimer individuellement
#                 for entry in os.scandir(chemin_dossier):
#                     if entry.name == "lost+found":  # Ignore les dossiers protégés
#                         continue
#                     if entry.is_dir():
#                         shutil.rmtree(entry.path)
#                     else:
#                         os.remove(entry.path)
#                 print(f"Contenu supprimé dans : {chemin_dossier}")
#             except PermissionError as e:
#                 print(f"Permission refusée pour {chemin_dossier} ou son contenu : {e}")
#         else:
#             os.makedirs(chemin_dossier)
#             print(f"Dossier créé : {chemin_dossier}")

# Liste_chemin = ["/media/HDD1/Encodage/U", "/media/HDD1/Encodage/V"]
# create_mkdir_or_not(Liste_chemin)

# Liste_chemin=["D:/Merveille_TALLA/codes/vitesse_2D_devis/train/0","D:/Merveille_TALLA/codes/vitesse_2D_devis/train/1","D:/Merveille_TALLA/codes/vitesse_2D_devis/train/2"]
# create_mkdir_or_not(Liste_chemin)